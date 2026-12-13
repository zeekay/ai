// Copyright 2026 Hanzo AI Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package controllers

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestEngineStreamsAfterPrimary503(t *testing.T) {
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			t.Errorf("Engine received %s %s, want POST /v1/chat/completions", r.Method, r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var request struct {
			Model    string
			Stream   bool
			Messages []struct{ Role, Content string }
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode Engine request: %v", err)
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}
		if request.Model != "default" || !request.Stream || len(request.Messages) != 1 ||
			request.Messages[0].Role != "user" || request.Messages[0].Content != "Explain what this code does" {
			t.Errorf("unexpected Engine request: %+v", request)
		}
		streams([]string{"loop", "back"}, 4, 0, 2)(w, 0)
	}))
	t.Cleanup(engine.Close)

	parts, body := streamThroughEngineFallback(t, engine.URL)
	// Attribution: the requested model names every chunk, and its usage chunk
	// reaches the caller whole, ahead of the single [DONE] terminator.
	if n := strings.Count(body, `"model":"enso-auto"`); n != 5 {
		t.Errorf("model attribution on %d chunks, want 5:\n%s", n, body)
	}
	if !strings.Contains(body, `"usage":{"completion_tokens":2,"prompt_tokens":4,"prompt_tokens_details":{"cached_tokens":0},"total_tokens":6}`) {
		t.Errorf("usage chunk missing or altered:\n%s", body)
	}
	if strings.Count(body, "[DONE]") != 1 || !strings.HasSuffix(strings.TrimSpace(body), "data: [DONE]") {
		t.Errorf("want exactly one trailing [DONE]:\n%s", body)
	}
	if !slices.Equal(parts, []string{"loop", "back"}) {
		t.Errorf("content deltas = %q, want [loop back]", parts)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("Engine received %d calls, want 1", got)
	}
}

func TestEngineStreamsAfterPrimary503Live(t *testing.T) {
	endpoint := os.Getenv("HANZO_ENGINE_SMOKE_URL")
	if endpoint == "" {
		t.Skip("set HANZO_ENGINE_SMOKE_URL to a locally running Engine")
	}
	u, err := url.Parse(endpoint)
	if err != nil || u.Scheme != "http" || !net.ParseIP(u.Hostname()).IsLoopback() ||
		u.User != nil || u.Path != "" || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		t.Fatal("HANZO_ENGINE_SMOKE_URL must be an HTTP origin with a literal loopback IP")
	}

	_, _ = streamThroughEngineFallback(t, endpoint)
}

func streamThroughEngineFallback(t *testing.T, engineURL string) ([]string, string) {
	t.Helper()

	var calls atomic.Int32
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		declines(http.StatusServiceUnavailable, "primary overloaded")(w, 0)
	}))
	t.Cleanup(primary.Close)

	restore(t, engineFam)
	engineFam.providerFn = nil
	t.Setenv(engineFam.urlKey, engineURL)
	t.Setenv(engineFam.keyKey, "")
	// Keep the shared pool local and empty, so only Engine can answer the 503.
	pool := spareFamily(t, primary.URL, "unused:free")
	pool.spares = nil

	c, refused := streamTurn(t, freeLaneTo(t, primary.URL), "enso-auto")
	if len(refused) != 0 || answered(c) != http.StatusOK {
		t.Fatalf("status=%d refusals=%+v, want Engine's 200", answered(c), refused)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("primary received %d calls, want 1", got)
	}
	contentType := string(c.Fiber().Response().Header.ContentType())
	if media, _, err := mime.ParseMediaType(contentType); err != nil || media != "text/event-stream" {
		t.Fatalf("Content-Type=%q, want text/event-stream", contentType)
	}

	var parts []string
	var finished, done bool
	body := drain(t, c)
	scanner := bufio.NewScanner(strings.NewReader(body))
	for scanner.Scan() {
		data, ok := strings.CutPrefix(scanner.Text(), "data:")
		if !ok {
			continue
		}
		if done {
			t.Fatal("received another data frame after [DONE]")
		}
		data = strings.TrimSpace(data)
		if data == "[DONE]" {
			done = true
			continue
		}
		var chunk struct {
			Error   json.RawMessage
			Choices []struct {
				Delta        struct{ Content string }
				FinishReason string `json:"finish_reason"`
			}
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("invalid SSE JSON: %v", err)
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			t.Fatalf("error frame reached the caller: %s", chunk.Error)
		}
		for _, choice := range chunk.Choices {
			if choice.Delta.Content != "" {
				parts = append(parts, choice.Delta.Content)
			}
			finished = finished || choice.FinishReason != ""
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read SSE: %v", err)
	}
	if len(parts) == 0 || !finished || !done {
		t.Fatalf("incomplete Engine stream: content=%q finish=%t done=%t", parts, finished, done)
	}
	return parts, body
}

// streamWith runs a streamed free-lane turn against a primary, with a local Engine
// behind it, on a request context the caller may cancel. It returns the controller
// and the Engine's call count.
func streamWith(t *testing.T, ctx context.Context, primaryURL string) (*ApiController, *atomic.Int32) {
	t.Helper()
	var engineCalls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		engineCalls.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		streams([]string{"engine"}, 1, 0, 1)(w, 0)
	}))
	t.Cleanup(engine.Close)

	restore(t, engineFam)
	engineFam.providerFn = nil
	t.Setenv(engineFam.urlKey, engine.URL)
	t.Setenv(engineFam.keyKey, "")
	pool := spareFamily(t, primaryURL, "unused:free")
	pool.spares = nil

	body := []byte(`{"model":"enso-auto","stream":true,"messages":[{"role":"user","content":"Explain what this code does"}]}`)
	c := visit(http.MethodPost, "/v1/chat/completions")
	c.Fiber().Request().SetBody(body)
	c.SetContext(ctx)
	if out := c.pipeToFamily(freeLaneTo(t, primaryURL), "chat/completions", "openai", "enso-auto", body, true, 0, "acme", nil, false, nil, time.Now()); out != nil {
		t.Fatalf("attempts=%+v, want the primary's stream committed", out)
	}
	return c, &engineCalls
}

// A CALLER WHO HANGS UP MID-STREAM CANCELS THE UPSTREAM CALL. The primary has sent
// bytes, so the Engine is never asked (no fallback after partial output), the
// primary's request is cancelled, and nothing is left running.
func TestStreamCancelledMidAnswerCancelsUpstreamAndNeverFallsBack(t *testing.T) {
	var calls atomic.Int32
	sent1 := make(chan struct{})
	upstreamGone := make(chan struct{})
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"id":"up-1","object":"chat.completion.chunk","created":1,"model":"a-up","choices":[{"index":0,"delta":{"role":"assistant","content":"par"}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		close(sent1)
		<-r.Context().Done()
		close(upstreamGone)
	}))
	t.Cleanup(primary.Close)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	c, engineCalls := streamWith(t, ctx, primary.URL)
	before := runtime.NumGoroutine() // servers are up; only the request's own goroutines follow

	drained := make(chan string, 1)
	go func() { drained <- drain(t, c) }()

	select {
	case <-sent1:
	case <-time.After(10 * time.Second):
		t.Fatal("primary never streamed its first chunk")
	}
	cancel() // the client hangs up

	select {
	case <-upstreamGone:
	case <-time.After(10 * time.Second):
		t.Fatal("upstream request was not cancelled after the client hung up")
	}
	var body string
	select {
	case body = <-drained:
	case <-time.After(10 * time.Second):
		t.Fatal("relay did not return after the client hung up")
	}
	if strings.Contains(body, "engine") || strings.Contains(body, "[DONE]") {
		t.Errorf("a cancelled stream was completed or answered by the Engine:\n%s", body)
	}
	if got := engineCalls.Load(); got != 0 {
		t.Errorf("Engine received %d calls after cancel, want 0", got)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("primary received %d calls, want 1", got)
	}
	primary.CloseClientConnections()
	http.DefaultTransport.(*http.Transport).CloseIdleConnections()
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before {
		buf := make([]byte, 1<<16)
		t.Errorf("goroutines %d -> %d after cancel:\n%s", before, after, buf[:runtime.Stack(buf, true)])
	}
}

// A STREAM THAT BREAKS AFTER BYTES WENT OUT IS NOT FALLEN BACK FROM. The Engine
// answers a 503 that came before any byte, never a stream that already spoke.
func TestStreamBrokenAfterPartialOutputNeverFallsBack(t *testing.T) {
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, `data: {"id":"up-1","object":"chat.completion.chunk","created":1,"model":"a-up","choices":[{"index":0,"delta":{"role":"assistant","content":"par"}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		conn, _, err := w.(http.Hijacker).Hijack()
		if err == nil {
			conn.Close()
		}
	}))
	t.Cleanup(primary.Close)

	c, engineCalls := streamWith(t, context.Background(), primary.URL)
	body := drain(t, c)
	if got := engineCalls.Load(); got != 0 {
		t.Errorf("Engine received %d calls after partial output, want 0", got)
	}
	if strings.Contains(body, "engine") {
		t.Errorf("Engine's answer was spliced after partial output:\n%s", body)
	}
}
