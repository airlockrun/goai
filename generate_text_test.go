package goai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	goaierrors "github.com/airlockrun/goai/errors"
	"github.com/airlockrun/goai/message"
	"github.com/airlockrun/goai/output"
	"github.com/airlockrun/goai/schema"
	"github.com/airlockrun/goai/stream"
	"github.com/airlockrun/goai/testutil"
	"github.com/airlockrun/goai/tool"
)

// Tests for GenerateText and StreamText using MockModel
// Source: ai-sdk/packages/ai/src/generate-text/generate-text.test.ts
// Source: ai-sdk/packages/ai/src/generate-text/stream-text.test.ts

func newMockModel(t testing.TB, config testutil.MockConfig) *testutil.MockModel {
	t.Helper()
	m, err := testutil.NewMockModel(config)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestGenerateText_BasicUsage(t *testing.T) {
	t.Run("should generate text", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse("Hello, world!", testutil.MockUsage(10, 20))}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("Say hello"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if result.Text != "Hello, world!" {
			t.Errorf("expected 'Hello, world!', got '%s'", result.Text)
		}
		if result.FinishReason != stream.FinishReasonStop {
			t.Errorf("expected stop finish reason, got %s", result.FinishReason)
		}
		if result.Usage.InputTotal() != 10 {
			t.Errorf("expected 10 prompt tokens, got %d", result.Usage.InputTotal())
		}
		if result.Usage.OutputTotal() != 20 {
			t.Errorf("expected 20 completion tokens, got %d", result.Usage.OutputTotal())
		}
	})

	t.Run("should record messages correctly", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse("Response text", testutil.MockUsage(5, 10))}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewSystemMessage("You are helpful"),
				message.NewUserMessage("Hello"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Should have original messages + assistant response
		if len(result.Response.Messages) != 3 {
			t.Fatalf("expected 3 messages, got %d", len(result.Response.Messages))
		}

		// Last message should be assistant
		lastMsg := result.Response.Messages[2]
		if lastMsg.Role != message.RoleAssistant {
			t.Errorf("expected assistant role, got %s", lastMsg.Role)
		}
	})

	t.Run("should capture tool calls", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockToolCallResponse(
				"call_123",
				"get_weather",
				map[string]string{"location": "NYC"},
				testutil.MockUsage(15, 25),
			)}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("What's the weather?"),
			},
			Tools: tool.Set{
				"get_weather": tool.Tool{
					Name:        "get_weather",
					Description: "Get weather",
					InputSchema: json.RawMessage(`{"type":"object"}`),
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if len(result.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(result.ToolCalls))
		}
		if result.ToolCalls[0].Name != "get_weather" {
			t.Errorf("expected tool name 'get_weather', got '%s'", result.ToolCalls[0].Name)
		}
		if result.FinishReason != stream.FinishReasonToolCalls {
			t.Errorf("expected tool-calls finish reason, got %s", result.FinishReason)
		}
	})

	t.Run("RefineToolInput rewrites tool input before exposure", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockToolCallResponse(
				"call_1",
				"echo",
				map[string]string{"text": ""},
				testutil.MockUsage(1, 1),
			)}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			Messages: []message.Message{message.NewUserMessage("hi")},
			Tools: tool.Set{
				"echo": tool.Tool{
					Name:        "echo",
					Description: "echo",
					InputSchema: json.RawMessage(`{"type":"object"}`),
				},
			},
			RefineToolInput: func(name string, in json.RawMessage) (json.RawMessage, error) {
				if name != "echo" {
					t.Errorf("unexpected tool name %s", name)
				}
				// Replace empty-string text with a sentinel.
				return json.RawMessage(`{"text":"refined"}`), nil
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(result.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(result.ToolCalls))
		}
		if string(result.ToolCalls[0].Input) != `{"text":"refined"}` {
			t.Errorf("expected refined input, got %s", string(result.ToolCalls[0].Input))
		}
	})

	t.Run("RefineToolInput error fails the call", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockToolCallResponse(
				"call_1",
				"echo",
				map[string]string{"text": "hi"},
				testutil.MockUsage(1, 1),
			)}})
		_, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			Messages: []message.Message{message.NewUserMessage("hi")},
			Tools: tool.Set{
				"echo": tool.Tool{Name: "echo", InputSchema: json.RawMessage(`{"type":"object"}`)},
			},
			RefineToolInput: func(name string, in json.RawMessage) (json.RawMessage, error) {
				return nil, errors.New("boom")
			},
		})
		if err == nil || !strings.Contains(err.Error(), "refineToolInput") {
			t.Errorf("expected refineToolInput error, got %v", err)
		}
	})

	t.Run("should pass model input correctly", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse("test", testutil.MockUsage(1, 1))}})

		temp := 0.7
		topP := 0.9
		maxTokens := 100

		_, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("test"),
			},
			Temperature:     &temp,
			TopP:            &topP,
			MaxOutputTokens: &maxTokens,
			StopSequences:   []string{"END"},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if len(model.Requests()) != 1 {
			t.Fatalf("expected 1 call, got %d", len(model.Requests()))
		}

		input := model.Requests()[0]
		if *input.Temperature != 0.7 {
			t.Errorf("expected temperature 0.7, got %f", *input.Temperature)
		}
		if *input.TopP != 0.9 {
			t.Errorf("expected topP 0.9, got %f", *input.TopP)
		}
		if *input.MaxOutputTokens != 100 {
			t.Errorf("expected maxTokens 100, got %d", *input.MaxOutputTokens)
		}
		if len(input.StopSequences) != 1 || input.StopSequences[0] != "END" {
			t.Errorf("expected stop sequence [END], got %v", input.StopSequences)
		}
	})
}

func TestStreamText_ValidatesProviderToolCalls(t *testing.T) {
	runJS := tool.Tool{Name: "run_js", InputSchema: json.RawMessage(`{"type":"object"}`)}
	tests := []struct {
		name  string
		tools tool.Set
		call  stream.ToolCallEvent
		want  string
	}{
		{name: "namespace", tools: tool.Set{"run_js": runJS}, call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "tools", Input: json.RawMessage(`{"get_organization":"value"}`)}, want: "unavailable tool"},
		{name: "JavaScript tool binding", tools: tool.Set{"run_js": runJS}, call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "tools.get_organization", Input: json.RawMessage(`{"identifier":"value"}`)}, want: "unavailable tool"},
		{name: "JavaScript connector binding", tools: tool.Set{"run_js": runJS}, call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "conn.checko.request", Input: json.RawMessage(`{"path":"/"}`)}, want: "unavailable tool"},
		{name: "malformed arguments", tools: tool.Set{"run_js": runJS}, call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "run_js", Input: json.RawMessage(`{"code":`)}, want: "Invalid input for tool"},
		{name: "no advertised tools", call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "run_js", Input: json.RawMessage(`{}`)}, want: "unavailable tool"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := newMockModel(t, testutil.MockConfig{ID: "fixture",
				Default: &testutil.MockResponse{Events: []stream.Event{
					{Type: stream.EventToolCall, Data: tt.call},
					{Type: stream.EventFinish, Data: stream.FinishEvent{FinishReason: stream.FinishReasonToolCalls}},
				}}})
			executor := &recordingToolExecutor{}
			var reported []error
			result, err := StreamText(t.Context(), stream.Input{
				Model: model, Tools: tt.tools, Executor: executor,
				OnError: func(err error) { reported = append(reported, err) },
			})
			if err != nil {
				t.Fatalf("StreamText() error = %v", err)
			}
			var errorEvents, toolEvents int
			var toolError stream.ToolErrorEvent
			for event := range result.FullStream {
				switch event.Type {
				case stream.EventError:
					errorEvents++
				case stream.EventToolCall:
					toolEvents++
				case stream.EventToolError:
					toolError = event.Data.(stream.ToolErrorEvent)
				}
			}
			_, err = result.Text()
			if err != nil || len(reported) != 0 {
				t.Fatalf("terminal error = %v, reported = %v", err, reported)
			}
			if errorEvents != 0 || toolError.ToolCallID != tt.call.ToolCallID || toolError.ToolName != tt.call.ToolName || message.ToolOutcome(toolError.Output) != "error" || toolEvents != 1 || len(executor.calls) != 0 {
				t.Fatalf("error events = %d, tool error = %+v, tool events = %d, executor calls = %v", errorEvents, toolError, toolEvents, executor.calls)
			}
			if text := message.ToolOutputText(toolError.Output); !strings.Contains(text, tt.want) {
				t.Fatalf("tool error = %q, want %q", text, tt.want)
			}
		})
	}
}

func TestStreamText_ValidAndRepairedToolCalls(t *testing.T) {
	runJS := tool.Tool{Name: "run_js", InputSchema: json.RawMessage(`{"type":"object"}`)}
	tests := []struct {
		name   string
		call   stream.ToolCallEvent
		repair func(stream.FailedToolCall) (*stream.RepairedToolCall, error)
	}{
		{name: "valid", call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "run_js", Input: json.RawMessage(`{"code":"return 1"}`)}},
		{name: "repaired", call: stream.ToolCallEvent{ToolCallID: "call_1", ToolName: "tools.get_organization", Input: json.RawMessage(`{"identifier":"value"}`)}, repair: func(failed stream.FailedToolCall) (*stream.RepairedToolCall, error) {
			if failed.ToolName != "tools.get_organization" || !errors.Is(failed.Error, goaierrors.ErrNoSuchTool) {
				t.Fatalf("failed call = %+v", failed)
			}
			return &stream.RepairedToolCall{ToolName: "run_js", Input: json.RawMessage(`{"code":"return await tools.get_organization({identifier:\"value\"})"}`)}, nil
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := newMockModel(t, testutil.MockConfig{ID: "fixture",
				Default: &testutil.MockResponse{Events: []stream.Event{
					{Type: stream.EventToolCall, Data: tt.call},
					{Type: stream.EventFinish, Data: stream.FinishEvent{FinishReason: stream.FinishReasonToolCalls}},
				}}})
			executor := &recordingToolExecutor{}
			result, err := StreamText(t.Context(), stream.Input{
				Model: model, Tools: tool.Set{"run_js": runJS}, Executor: executor, RepairToolCall: tt.repair,
			})
			if err != nil {
				t.Fatalf("StreamText() error = %v", err)
			}
			var calls []stream.ToolCallEvent
			for event := range result.FullStream {
				if call, ok := event.Data.(stream.ToolCallEvent); ok {
					calls = append(calls, call)
				}
			}
			if _, err := result.Text(); err != nil {
				t.Fatal(err)
			}
			if len(calls) != 1 || calls[0].ToolName != "run_js" || len(executor.calls) != 1 || executor.calls[0] != "run_js" {
				t.Fatalf("events = %+v, executor calls = %v", calls, executor.calls)
			}
		})
	}
}

func TestModelToolCallCorrection(t *testing.T) {
	for _, api := range []string{"stream", "generate"} {
		for _, mode := range []stream.ToolCallExecutionMode{stream.ToolCallExecutionSync, stream.ToolCallExecutionAsync} {
			t.Run(api+"/"+string(mode), func(t *testing.T) {
				var effects atomic.Int32
				runJS := tool.New("run_js").Schema(json.RawMessage(`{"type":"object"}`)).Execute(func(_ context.Context, _ json.RawMessage, _ tool.CallOptions) (tool.Result, error) {
					effects.Add(1)
					return tool.Result{Output: "effect receipt"}, nil
				}).Build()
				model := newMockModel(t, testutil.MockConfig{ID: "correction", Responses: []testutil.MockResponse{
					{Events: []stream.Event{
						{Type: stream.EventToolCall, Data: stream.ToolCallEvent{ToolCallID: "valid", ToolName: "run_js", Input: json.RawMessage(`{"code":"effect"}`)}},
						{Type: stream.EventToolCall, Data: stream.ToolCallEvent{ToolCallID: "unknown", ToolName: "platform.inspectApp", Input: json.RawMessage(`{"malformed":`)}},
						{Type: stream.EventToolCall, Data: stream.ToolCallEvent{ToolCallID: "valid-2", ToolName: "run_js", Input: json.RawMessage(`{"code":"another effect"}`)}},
						{Type: stream.EventFinish, Data: stream.FinishEvent{FinishReason: stream.FinishReasonToolCalls}},
					}},
					{ToolCalls: []stream.ToolCall{{ID: "corrected", Name: "run_js", Input: json.RawMessage(`{"code":"return 1"}`)}}},
					{Text: "done"},
				}})
				input := stream.Input{Model: model, Tools: tool.Set{"run_js": runJS, "hidden": tool.New("hidden").Build()}, ActiveTools: []string{"run_js"}, MaxSteps: 3, ToolCallExecutionMode: mode}
				if api == "stream" {
					result, err := StreamText(t.Context(), input)
					if err != nil {
						t.Fatal(err)
					}
					var errors, corrections int
					for event := range result.FullStream {
						if event.Type == stream.EventError {
							errors++
						}
						if event.Type == stream.EventToolError {
							corrections++
						}
					}
					if text, err := result.Text(); err != nil || text != "done" || errors != 0 || corrections != 1 {
						t.Fatalf("text=%q error=%v terminal=%d corrections=%d", text, err, errors, corrections)
					}
				} else {
					result, err := GenerateText(t.Context(), input)
					if err != nil || result.Text != "done" {
						t.Fatalf("result=%+v error=%v", result, err)
					}
				}
				requests := model.Requests()
				if effects.Load() != 3 || len(requests) != 3 {
					t.Fatalf("effects=%d model requests=%d", effects.Load(), len(requests))
				}
				var callFound, resultFound bool
				var receipts int
				for _, msg := range requests[1].Messages {
					for _, part := range msg.Content.Parts {
						switch p := part.(type) {
						case message.ToolCallPart:
							if p.ID == "unknown" {
								callFound = p.Name == "platform.inspectApp" && string(p.Input) == `{}`
							}
						case message.ToolResultPart:
							if p.ToolCallID == "unknown" {
								text := message.ToolOutputText(p.Output)
								resultFound = p.ToolName == "platform.inspectApp" && message.ToolOutcome(p.Output) == "error" && strings.Contains(text, "unavailable tool") && strings.Contains(text, "run_js") && !strings.Contains(text, "hidden") && !strings.Contains(text, "Invalid input")
							}
							if (p.ToolCallID == "valid" || p.ToolCallID == "valid-2") && message.ToolOutputText(p.Output) == "effect receipt" {
								receipts++
							}
						}
					}
				}
				if !callFound || !resultFound || receipts != 2 {
					t.Fatalf("paired correction=%v/%v sibling receipts=%d", callFound, resultFound, receipts)
				}
			})
		}
	}
}

func TestStreamText_InvalidToolIdentityIsTerminal(t *testing.T) {
	for _, id := range []string{"", "duplicate"} {
		t.Run(id, func(t *testing.T) {
			model := newMockModel(t, testutil.MockConfig{ID: "identity", Default: &testutil.MockResponse{ToolCalls: []stream.ToolCall{
				{ID: id, Name: "run_js", Input: json.RawMessage(`{}`)},
				{ID: id, Name: "unknown", Input: json.RawMessage(`{}`)},
			}}})
			executor := &recordingToolExecutor{}
			result, err := StreamText(t.Context(), stream.Input{Model: model, Tools: tool.Set{"run_js": tool.New("run_js").Build()}, Executor: executor, MaxSteps: 5})
			if err != nil {
				t.Fatal(err)
			}
			for range result.FullStream {
			}
			if _, err := result.Text(); err == nil || !strings.Contains(err.Error(), "invalid tool call identity") || len(executor.calls) != 0 || len(model.Requests()) != 1 {
				t.Fatalf("error=%v executions=%v requests=%d", err, executor.calls, len(model.Requests()))
			}
		})
	}
}

func TestRejectedToolCallSettlesAlongsideFatalSibling(t *testing.T) {
	for _, mode := range []stream.ToolCallExecutionMode{stream.ToolCallExecutionSync, stream.ToolCallExecutionAsync} {
		t.Run(string(mode), func(t *testing.T) {
			executor := &recordingToolExecutor{errors: map[string]error{"gated": markedFatalError{fatal: true}}}
			results, err := executeTools(t.Context(), executor, []stream.ToolCall{
				{ID: "gate", Name: "gated", Input: json.RawMessage(`{}`)},
				{ID: "unknown", Name: "unavailable", Input: json.RawMessage(`{}`)},
			}, mode, map[string]error{"unknown": &goaierrors.NoSuchToolError{ToolName: "unavailable"}})
			if err == nil || len(executor.calls) != 1 || executor.calls[0] != "gated" || len(results) != 1 || results[0].ToolCallID != "unknown" || message.ToolOutcome(results[0].Output) != "error" {
				t.Fatalf("error=%v dispatched=%v results=%+v", err, executor.calls, results)
			}
		})
	}
}

func TestStreamText_BasicUsage(t *testing.T) {
	t.Run("should stream text chunks", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockStreamedTextResponse(
				[]string{"Hello", ", ", "world", "!"},
				testutil.MockUsage(10, 4),
			)}})

		result, err := StreamText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("Say hello"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Collect all events
		var events []stream.Event
		for event := range result.FullStream {
			events = append(events, event)
		}

		// Should have: start-step, text-start, 4 text-deltas, text-end, finish-step, finish = 9 events
		// (start-step and final finish are added by multi-step loop)
		if len(events) < 7 {
			t.Fatalf("expected at least 7 events, got %d", len(events))
		}

		// Check final text
		text, err := result.Text()
		if err != nil {
			t.Fatalf("text error: %v", err)
		}
		if text != "Hello, world!" {
			t.Errorf("expected 'Hello, world!', got '%s'", text)
		}
	})

	t.Run("should provide usage after completion", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse("test", testutil.MockUsage(100, 50))}})

		result, err := StreamText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("test"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Drain events
		for range result.FullStream {
		}

		usage, err := result.Usage()
		if err != nil {
			t.Fatalf("usage error: %v", err)
		}
		if usage.InputTotal() != 100 {
			t.Errorf("expected 100 prompt tokens, got %d", usage.InputTotal())
		}
		if usage.OutputTotal() != 50 {
			t.Errorf("expected 50 completion tokens, got %d", usage.OutputTotal())
		}
	})

	t.Run("should capture tool calls", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextWithToolCallResponse(
				"I'll check the weather",
				"call_456",
				"get_weather",
				map[string]string{"location": "London"},
				testutil.MockUsage(20, 30),
			)}})

		result, err := StreamText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("What's the weather in London?"),
			},
			Tools: tool.Set{
				"get_weather": {Name: "get_weather", InputSchema: json.RawMessage(`{"type":"object"}`)},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Drain events
		for range result.FullStream {
		}

		toolCalls := result.ToolCalls()
		if len(toolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(toolCalls))
		}
		if toolCalls[0].Name != "get_weather" {
			t.Errorf("expected 'get_weather', got '%s'", toolCalls[0].Name)
		}
		if toolCalls[0].ID != "call_456" {
			t.Errorf("expected 'call_456', got '%s'", toolCalls[0].ID)
		}
	})
}

func TestStreamText_RetriesStreamSetupErrors(t *testing.T) {
	attempts := 0
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(ctx context.Context, options *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			if attempts == 1 {
				return nil, goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
					Message: "temporarily unavailable", StatusCode: 502,
					ResponseHeaders: map[string]string{"Retry-After": "0"},
				})
			}
			events := make(chan stream.Event, 4)
			for _, event := range testutil.MockTextResponse("recovered", testutil.MockUsage(1, 1)) {
				events <- event
			}
			close(events)
			return events, nil
		}})

	result, err := StreamText(context.Background(), stream.Input{
		Model: model, Messages: []message.Message{message.NewUserMessage("hello")},
	})
	if err != nil {
		t.Fatal(err)
	}
	text, err := result.Text()
	if err != nil {
		t.Fatal(err)
	}
	if text != "recovered" {
		t.Fatalf("text = %q, want recovered", text)
	}
	if attempts != 2 {
		t.Fatalf("attempts = %d, want 2", attempts)
	}
}

func TestStreamText_ExplicitZeroDisablesRetries(t *testing.T) {
	attempts := 0
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			return nil, goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
				Message: "temporarily unavailable", StatusCode: 502,
			})
		}})
	maxRetries := 0

	result, err := StreamText(context.Background(), stream.Input{
		Model: model, Messages: []message.Message{message.NewUserMessage("hello")}, MaxRetries: maxRetries, MaxRetriesSet: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := result.Text(); err == nil {
		t.Fatal("Text() error = nil, want setup error")
	}
	if attempts != 1 {
		t.Fatalf("attempts = %d, want 1", attempts)
	}
}

func TestStreamText_LegacyPositiveMaxRetriesStillApplies(t *testing.T) {
	attempts := 0
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			return nil, goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
				Message: "temporarily unavailable", StatusCode: 502,
				ResponseHeaders: map[string]string{"Retry-After": "0"},
			})
		}})

	result, err := StreamText(context.Background(), stream.Input{
		Model: model, MaxRetries: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := result.Text(); err == nil {
		t.Fatal("Text() error = nil, want setup error")
	}
	if attempts != 2 {
		t.Fatalf("attempts = %d, want 2", attempts)
	}
}

func TestStreamText_RetriesAsyncSetupErrorBeforeContent(t *testing.T) {
	attempts := 0
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			events := make(chan stream.Event, 16)
			events <- stream.Event{Type: stream.EventStart, Data: stream.StartEvent{}}
			events <- stream.Event{Type: stream.EventStartStep, Data: stream.StartStepEvent{}}
			if attempts == 1 {
				events <- stream.Event{Type: stream.EventError, Data: stream.ErrorEvent{Error: goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
					Message: "temporarily unavailable", StatusCode: 502, ResponseHeaders: map[string]string{"Retry-After": "0"},
				})}}
			} else {
				for _, event := range testutil.MockTextResponse("recovered", testutil.MockUsage(1, 1)) {
					events <- event
				}
			}
			close(events)
			return events, nil
		}})

	result, err := StreamText(context.Background(), stream.Input{
		Model: model, Messages: []message.Message{message.NewUserMessage("hello")},
	})
	if err != nil {
		t.Fatal(err)
	}
	text, err := result.Text()
	if err != nil {
		t.Fatal(err)
	}
	if text != "recovered" || attempts != 2 {
		t.Fatalf("text = %q, attempts = %d; want recovered after 2 attempts", text, attempts)
	}
}

func TestStreamText_DoesNotRetryAsyncErrorAfterContent(t *testing.T) {
	attempts := 0
	streamErr := goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
		Message:         "stream disconnected",
		Cause:           errors.New("connection reset"),
		IsRetryable:     true,
		IsRetryableSet:  true,
		ResponseHeaders: map[string]string{"Retry-After": "0"},
	})
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			events := make(chan stream.Event, 5)
			events <- stream.Event{Type: stream.EventStart, Data: stream.StartEvent{}}
			events <- stream.Event{Type: stream.EventStartStep, Data: stream.StartStepEvent{}}
			events <- stream.Event{Type: stream.EventTextStart, Data: stream.TextStartEvent{}}
			events <- stream.Event{Type: stream.EventTextDelta, Data: stream.TextDeltaEvent{Text: "partial"}}
			events <- stream.Event{Type: stream.EventError, Data: stream.ErrorEvent{Error: streamErr}}
			close(events)
			return events, nil
		}})

	result, err := StreamText(context.Background(), stream.Input{
		Model: model, Messages: []message.Message{message.NewUserMessage("hello")},
	})
	if err != nil {
		t.Fatal(err)
	}
	text, err := result.Text()
	if !errors.Is(err, streamErr) {
		t.Fatalf("Text() error = %v, want %v", err, streamErr)
	}
	if text != "partial" {
		t.Fatalf("text = %q, want partial", text)
	}
	if attempts != 1 {
		t.Fatalf("attempts = %d, want 1", attempts)
	}
}

func TestStreamText_ClosedSetupStreamFails(t *testing.T) {
	tests := []struct {
		name  string
		start bool
	}{
		{name: "empty"},
		{name: "start only", start: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := newMockModel(t, testutil.MockConfig{ID: "fixture",
				Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
					events := make(chan stream.Event, 1)
					if tt.start {
						events <- stream.Event{Type: stream.EventStart, Data: stream.StartEvent{}}
					}
					close(events)
					return events, nil
				}})
			result, err := StreamText(context.Background(), stream.Input{Model: model})
			if err != nil {
				t.Fatal(err)
			}
			text, err := result.Text()
			if !errors.Is(err, goaierrors.ErrInvalidResponse) {
				t.Fatalf("Text() error = %v, want invalid response", err)
			}
			if text != "" {
				t.Fatalf("text = %q, want empty", text)
			}
		})
	}
}

func TestStreamText_RejectsNilSetupStream(t *testing.T) {
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			return nil, nil
		}})
	result, err := StreamText(context.Background(), stream.Input{Model: model, MaxRetriesSet: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := result.Text(); err == nil || !strings.Contains(err.Error(), "nil event stream") {
		t.Fatalf("Text() error = %v, want nil stream error", err)
	}
}

func TestStreamText_RejectsNegativeModelSetupRetries(t *testing.T) {
	model := setupRetriesModel{
		Model: newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: []stream.Event{}}}),
		max: -1,
	}
	result, err := StreamText(context.Background(), stream.Input{Model: model})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := result.Text(); err == nil || !strings.Contains(err.Error(), "maxRetries") {
		t.Fatalf("Text() error = %v, want maxRetries validation", err)
	}
}

func TestGenerateText_RetriesStreamSetupErrors(t *testing.T) {
	attempts := 0
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Stream: func(context.Context, *stream.CallOptions) (<-chan stream.Event, error) {
			attempts++
			if attempts == 1 {
				return nil, goaierrors.NewAPICallError(goaierrors.APICallErrorOptions{
					Message: "temporarily unavailable", StatusCode: 502, ResponseHeaders: map[string]string{"Retry-After": "0"},
				})
			}
			events := make(chan stream.Event, 4)
			for _, event := range testutil.MockTextResponse("recovered", testutil.MockUsage(1, 1)) {
				events <- event
			}
			close(events)
			return events, nil
		}})

	result, err := GenerateText(context.Background(), stream.Input{
		Model: model, Messages: []message.Message{message.NewUserMessage("hello")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "recovered" || attempts != 2 {
		t.Fatalf("text = %q, attempts = %d; want recovered after 2 attempts", result.Text, attempts)
	}
}

type setupRetriesModel struct {
	stream.Model
	max int
}

func (m setupRetriesModel) SetupMaxRetries() (int, bool) {
	return m.max, true
}

func TestStreamText_TerminalErrorAccessors(t *testing.T) {
	streamErr := errors.New("stream disconnected")
	model := newMockModel(t, testutil.MockConfig{ID: "fixture",
		Default: &testutil.MockResponse{Events: []stream.Event{
			{Type: stream.EventTextStart, Data: stream.TextStartEvent{}},
			{Type: stream.EventTextDelta, Data: stream.TextDeltaEvent{Text: "partial"}},
			{Type: stream.EventError, Data: stream.ErrorEvent{Error: streamErr}},
		}}})

	var onError error
	result, err := StreamText(context.Background(), stream.Input{
		Model:    model,
		Messages: []message.Message{message.NewUserMessage("say something")},
		OnError: func(err error) {
			onError = err
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var sawError, sawFinish bool
	for event := range result.FullStream {
		switch event.Type {
		case stream.EventError:
			sawError = true
		case stream.EventFinish:
			sawFinish = true
		}
	}

	if !sawError {
		t.Fatal("expected error event")
	}
	if sawFinish {
		t.Fatal("did not expect final finish after terminal error")
	}
	if !errors.Is(onError, streamErr) {
		t.Fatalf("expected OnError to receive stream error, got %v", onError)
	}

	text, err := result.Text()
	if !errors.Is(err, streamErr) {
		t.Fatalf("expected text error %v, got %v", streamErr, err)
	}
	if text != "partial" {
		t.Fatalf("expected partial text, got %q", text)
	}

	finishReason, err := result.FinishReason()
	if !errors.Is(err, streamErr) {
		t.Fatalf("expected finish reason error %v, got %v", streamErr, err)
	}
	if finishReason != stream.FinishReasonError {
		t.Fatalf("expected finish reason error, got %q", finishReason)
	}

	_, err = result.Usage()
	if !errors.Is(err, streamErr) {
		t.Fatalf("expected usage error %v, got %v", streamErr, err)
	}
}

func TestGenerateText_WithMultipleResponses(t *testing.T) {
	t.Run("should handle sequential calls with different responses", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockTextResponse("First response", testutil.MockUsage(10, 10))},
				{Events: testutil.MockTextResponse("Second response", testutil.MockUsage(10, 15))},
			}})

		// First call
		result1, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			Messages: []message.Message{message.NewUserMessage("First")},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if result1.Text != "First response" {
			t.Errorf("expected 'First response', got '%s'", result1.Text)
		}

		// Second call
		result2, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			Messages: []message.Message{message.NewUserMessage("Second")},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if result2.Text != "Second response" {
			t.Errorf("expected 'Second response', got '%s'", result2.Text)
		}
	})
}

// Tests for multi-step tool loop (MaxSteps > 1)
// Source: ai-sdk/packages/ai/src/generate-text/generate-text.test.ts (options.stopWhen)

func TestGenerateText_MultiStep(t *testing.T) {
	t.Run("should execute tools and continue loop when MaxSteps > 1", func(t *testing.T) {
		// Step 1: Model returns tool call
		// Step 2: Tool executed, model returns final text
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse(
					"call_1",
					"get_weather",
					map[string]string{"location": "NYC"},
					testutil.MockUsage(10, 15),
				)},
				{Events: testutil.MockTextResponse("The weather in NYC is sunny.", testutil.MockUsage(20, 10))},
			}})

		var stepFinishCount int
		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("What's the weather in NYC?"),
			},
			MaxSteps: 3,
			Tools: tool.Set{
				"get_weather": tool.Tool{
					Name:        "get_weather",
					Description: "Get weather for a location",
					InputSchema: json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}}}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "Sunny, 72F"}, nil
					},
				},
			},
			OnStepEnd: func(step stream.StepResultData) {
				stepFinishCount++
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Should have 2 steps
		if len(result.Steps) != 2 {
			t.Errorf("expected 2 steps, got %d", len(result.Steps))
		}

		// Final text should be from step 2
		if result.Text != "The weather in NYC is sunny." {
			t.Errorf("expected final text 'The weather in NYC is sunny.', got '%s'", result.Text)
		}

		// OnStepEnd should be called twice
		if stepFinishCount != 2 {
			t.Errorf("expected onStepFinish to be called 2 times, got %d", stepFinishCount)
		}

		// Check step 1 had tool call
		if len(result.Steps[0].ToolCalls()) != 1 {
			t.Errorf("step 1 should have 1 tool call, got %d", len(result.Steps[0].ToolCalls()))
		}
		if result.Steps[0].FinishReason != stream.FinishReasonToolCalls {
			t.Errorf("step 1 finish reason should be tool-calls, got %s", result.Steps[0].FinishReason)
		}

		// Check step 2 had no tool calls
		if len(result.Steps[1].ToolCalls()) != 0 {
			t.Errorf("step 2 should have 0 tool calls, got %d", len(result.Steps[1].ToolCalls()))
		}
		if result.Steps[1].FinishReason != stream.FinishReasonStop {
			t.Errorf("step 2 finish reason should be stop, got %s", result.Steps[1].FinishReason)
		}

		// Check total usage is accumulated
		expectedPromptTokens := 30     // 10 + 20
		expectedCompletionTokens := 25 // 15 + 10
		if result.Usage.InputTotal() != expectedPromptTokens {
			t.Errorf("expected %d prompt tokens, got %d", expectedPromptTokens, result.Usage.InputTotal())
		}
		if result.Usage.OutputTotal() != expectedCompletionTokens {
			t.Errorf("expected %d completion tokens, got %d", expectedCompletionTokens, result.Usage.OutputTotal())
		}
	})

	t.Run("should stop at MaxSteps even if model keeps returning tool calls", func(t *testing.T) {
		// All steps return tool calls
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse("call_1", "search", map[string]string{"q": "1"}, testutil.MockUsage(10, 10))},
				{Events: testutil.MockToolCallResponse("call_2", "search", map[string]string{"q": "2"}, testutil.MockUsage(10, 10))},
				{Events: testutil.MockToolCallResponse("call_3", "search", map[string]string{"q": "3"}, testutil.MockUsage(10, 10))},
			}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("Search"),
			},
			MaxSteps: 2, // Limit to 2 steps
			Tools: tool.Set{
				"search": tool.Tool{
					Name:        "search",
					Description: "Search",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "result"}, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Should stop at 2 steps
		if len(result.Steps) != 2 {
			t.Errorf("expected 2 steps, got %d", len(result.Steps))
		}

		// Model should have been called twice
		if len(model.Requests()) != 2 {
			t.Errorf("expected 2 model calls, got %d", len(model.Requests()))
		}
	})

	t.Run("should include tool results in messages for next step", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse(
					"call_1",
					"get_data",
					map[string]string{"key": "test"},
					testutil.MockUsage(10, 10),
				)},
				{Events: testutil.MockTextResponse("Got the data.", testutil.MockUsage(20, 5))},
			}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("Get data"),
			},
			MaxSteps: 3,
			Tools: tool.Set{
				"get_data": tool.Tool{
					Name:        "get_data",
					Description: "Get data",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "data value"}, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Check second call had tool result message
		if len(model.Requests()) != 2 {
			t.Fatalf("expected 2 model calls, got %d", len(model.Requests()))
		}

		secondCallMessages := model.Requests()[1].Messages
		// Should have: user, assistant (with tool call), tool result
		if len(secondCallMessages) < 3 {
			t.Fatalf("expected at least 3 messages in second call, got %d", len(secondCallMessages))
		}

		// Last message should be tool role
		lastMsg := secondCallMessages[len(secondCallMessages)-1]
		if lastMsg.Role != message.RoleTool {
			t.Errorf("expected last message to be tool role, got %s", lastMsg.Role)
		}

		// Response messages should contain all messages
		if len(result.Response.Messages) < 4 {
			t.Errorf("expected at least 4 response messages, got %d", len(result.Response.Messages))
		}
	})

	t.Run("should default to single step (MaxSteps=1) when not specified", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse("call_1", "tool", map[string]string{}, testutil.MockUsage(10, 10))},
				{Events: testutil.MockTextResponse("Never reached", testutil.MockUsage(5, 5))},
			}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("test"),
			},
			// MaxSteps not set - should default to 1
			Tools: tool.Set{
				"tool": tool.Tool{
					Name:        "tool",
					Description: "A tool",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "result"}, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Should only have 1 step
		if len(result.Steps) != 1 {
			t.Errorf("expected 1 step, got %d", len(result.Steps))
		}

		// Model should only be called once
		if len(model.Requests()) != 1 {
			t.Errorf("expected 1 model call, got %d", len(model.Requests()))
		}
	})
}

func TestStreamText_MultiStep(t *testing.T) {
	t.Run("should stream events from all steps", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse(
					"call_1",
					"get_time",
					map[string]string{},
					testutil.MockUsage(10, 10),
				)},
				{Events: testutil.MockTextResponse("The time is 12:00", testutil.MockUsage(15, 8))},
			}})

		var stepFinishCount int
		result, err := StreamText(context.Background(), stream.Input{
			Model: model,
			Messages: []message.Message{
				message.NewUserMessage("What time is it?"),
			},
			MaxSteps: 3,
			Tools: tool.Set{
				"get_time": tool.Tool{
					Name:        "get_time",
					Description: "Get current time",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "12:00"}, nil
					},
				},
			},
			OnStepEnd: func(step stream.StepResultData) {
				stepFinishCount++
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Collect all events
		var events []stream.Event
		var toolResultEvents int
		var startStepEvents int
		for event := range result.FullStream {
			events = append(events, event)
			if event.Type == stream.EventToolResult {
				toolResultEvents++
			}
			if event.Type == stream.EventStartStep {
				startStepEvents++
			}
		}

		// Should have start-step events for each step
		if startStepEvents != 2 {
			t.Errorf("expected 2 start-step events, got %d", startStepEvents)
		}

		// Should have tool result event
		if toolResultEvents != 1 {
			t.Errorf("expected 1 tool result event, got %d", toolResultEvents)
		}

		// Final text should be from step 2
		text, err := result.Text()
		if err != nil {
			t.Fatalf("text error: %v", err)
		}
		if text != "The time is 12:00" {
			t.Errorf("expected 'The time is 12:00', got '%s'", text)
		}

		// OnStepEnd should be called twice
		if stepFinishCount != 2 {
			t.Errorf("expected onStepFinish to be called 2 times, got %d", stepFinishCount)
		}

		// Check accumulated usage
		usage, err := result.Usage()
		if err != nil {
			t.Fatalf("usage error: %v", err)
		}
		if usage.InputTotal() != 25 {
			t.Errorf("expected 25 prompt tokens, got %d", usage.InputTotal())
		}
		if usage.OutputTotal() != 18 {
			t.Errorf("expected 18 completion tokens, got %d", usage.OutputTotal())
		}
	})
}

func TestStopConditions(t *testing.T) {
	t.Run("StepCountIs should stop after N steps", func(t *testing.T) {
		condition := StepCountIs(3)

		// 0 steps - should not stop
		if condition(nil) {
			t.Error("should not stop at 0 steps")
		}

		// 2 steps - should not stop
		if condition([]StepResult{{}, {}}) {
			t.Error("should not stop at 2 steps")
		}

		// 3 steps - should stop
		if !condition([]StepResult{{}, {}, {}}) {
			t.Error("should stop at 3 steps")
		}
	})

	t.Run("HasToolCall should stop when tool is called", func(t *testing.T) {
		condition := HasToolCall("target_tool")

		// No steps - should not stop
		if condition(nil) {
			t.Error("should not stop with no steps")
		}

		// Step with different tool - should not stop
		steps := []StepResult{
			{Content: []ContentPart{ToolCallContentPart{ToolCall: stream.ToolCall{Name: "other_tool"}}}},
		}
		if condition(steps) {
			t.Error("should not stop with different tool")
		}

		// Step with target tool - should stop
		steps = []StepResult{
			{Content: []ContentPart{ToolCallContentPart{ToolCall: stream.ToolCall{Name: "target_tool"}}}},
		}
		if !condition(steps) {
			t.Error("should stop when target tool is called")
		}
	})

	t.Run("IsStopConditionMet should return true if any condition is met", func(t *testing.T) {
		conditions := []StopCondition{
			StepCountIs(5),
			HasToolCall("stop_tool"),
		}

		// Neither condition met
		steps := []StepResult{{}, {}}
		if IsStopConditionMet(conditions, steps) {
			t.Error("should not stop when no conditions are met")
		}

		// Step count met
		steps = []StepResult{{}, {}, {}, {}, {}}
		if !IsStopConditionMet(conditions, steps) {
			t.Error("should stop when step count is met")
		}

		// Tool call met (even though step count not met)
		steps = []StepResult{
			{Content: []ContentPart{ToolCallContentPart{ToolCall: stream.ToolCall{Name: "stop_tool"}}}},
		}
		if !IsStopConditionMet(conditions, steps) {
			t.Error("should stop when tool call condition is met")
		}
	})
}

// Tests for GenerateText with Output (structured output).
// Source: ai-sdk/packages/ai/src/generate-text/generate-text.test.ts (output option)

func TestGenerateText_Output(t *testing.T) {
	objectSchema, err := schema.FromType(struct {
		Sentiment  string  `json:"sentiment"`
		Confidence float64 `json:"confidence"`
	}{})
	if err != nil {
		t.Fatalf("schema build: %v", err)
	}

	t.Run("parses object output when finish reason is stop", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse(
				`{"sentiment":"positive","confidence":0.9}`,
				testutil.MockUsage(5, 10),
			)}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model: model,
			Output: output.Object(output.ObjectOptions{
				Schema: objectSchema,
				Name:   "Sentiment",
			}),
			Messages: []message.Message{
				message.NewUserMessage("Analyze: I love this"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		obj, ok := result.Output.(map[string]any)
		if !ok {
			t.Fatalf("expected map[string]any, got %T", result.Output)
		}
		if obj["sentiment"] != "positive" {
			t.Errorf("sentiment: got %v", obj["sentiment"])
		}
		if obj["confidence"] != 0.9 {
			t.Errorf("confidence: got %v", obj["confidence"])
		}
	})

	t.Run("sends ResponseFormat on every step", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse(
					"call_1", "lookup",
					map[string]string{"q": "x"},
					testutil.MockUsage(5, 5),
				)},
				{Events: testutil.MockTextResponse(`{"sentiment":"neutral","confidence":0.5}`, testutil.MockUsage(5, 10))},
			}})

		_, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			MaxSteps: 3,
			Output: output.Object(output.ObjectOptions{
				Schema: objectSchema,
			}),
			Tools: tool.Set{
				"lookup": tool.Tool{
					Name:        "lookup",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "neutral signal"}, nil
					},
				},
			},
			Messages: []message.Message{
				message.NewUserMessage("Decide"),
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if len(model.Requests()) != 2 {
			t.Fatalf("expected 2 stream calls, got %d", len(model.Requests()))
		}
		for i, call := range model.Requests() {
			if call.ResponseFormat == nil {
				t.Errorf("step %d: ResponseFormat was nil", i)
				continue
			}
			if call.ResponseFormat.Type != "json" {
				t.Errorf("step %d: ResponseFormat.Type = %q, want json", i, call.ResponseFormat.Type)
			}
		}
	})

	t.Run("combines tools with output - parses on final stop step", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Responses: []testutil.MockResponse{
				{Events: testutil.MockToolCallResponse(
					"call_1", "lookup",
					map[string]string{"q": "x"},
					testutil.MockUsage(5, 5),
				)},
				{Events: testutil.MockTextResponse(`{"sentiment":"positive","confidence":0.8}`, testutil.MockUsage(5, 10))},
			}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			MaxSteps: 3,
			Output: output.Object(output.ObjectOptions{
				Schema: objectSchema,
			}),
			Tools: tool.Set{
				"lookup": tool.Tool{
					Name:        "lookup",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: "x"}, nil
					},
				},
			},
			Messages: []message.Message{message.NewUserMessage("Decide")},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if len(result.Steps) != 2 {
			t.Fatalf("expected 2 steps, got %d", len(result.Steps))
		}
		if result.Steps[0].FinishReason != stream.FinishReasonToolCalls {
			t.Errorf("step 0 finish: got %s", result.Steps[0].FinishReason)
		}
		if result.Steps[1].FinishReason != stream.FinishReasonStop {
			t.Errorf("step 1 finish: got %s", result.Steps[1].FinishReason)
		}
		obj, ok := result.Output.(map[string]any)
		if !ok {
			t.Fatalf("expected parsed object, got %T (%v)", result.Output, result.Output)
		}
		if obj["sentiment"] != "positive" {
			t.Errorf("sentiment: got %v", obj["sentiment"])
		}
	})

	t.Run("does not parse output when finish reason is not stop", func(t *testing.T) {
		// MaxSteps=1 forces stop after the first step, even though it's a tool call.
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockToolCallResponse(
				"call_1", "noop",
				map[string]string{},
				testutil.MockUsage(5, 5),
			)}})

		result, err := GenerateText(context.Background(), stream.Input{
			Model:    model,
			MaxSteps: 1,
			Output: output.Object(output.ObjectOptions{
				Schema: objectSchema,
			}),
			Tools: tool.Set{
				"noop": tool.Tool{
					Name:        "noop",
					InputSchema: json.RawMessage(`{"type":"object"}`),
					Execute: func(ctx context.Context, input json.RawMessage, opts tool.CallOptions) (tool.Result, error) {
						return tool.Result{Output: ""}, nil
					},
				},
			},
			Messages: []message.Message{message.NewUserMessage("x")},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if result.Output != nil {
			t.Errorf("Output should be nil when last step did not stop, got %v", result.Output)
		}
	})
}

func TestStreamText_Output(t *testing.T) {
	objectSchema, err := schema.FromType(struct {
		Greeting string `json:"greeting"`
	}{})
	if err != nil {
		t.Fatalf("schema build: %v", err)
	}

	t.Run("parses object output via Result.Output closure", func(t *testing.T) {
		model := newMockModel(t, testutil.MockConfig{ID: "fixture",
			Default: &testutil.MockResponse{Events: testutil.MockTextResponse(
				`{"greeting":"hi"}`,
				testutil.MockUsage(2, 4),
			)}})

		res, err := StreamText(context.Background(), stream.Input{
			Model: model,
			Output: output.Object(output.ObjectOptions{
				Schema: objectSchema,
			}),
			Messages: []message.Message{message.NewUserMessage("greet")},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		// Drain the stream
		for range res.FullStream {
		}

		obj, ok := res.Output().(map[string]any)
		if !ok {
			t.Fatalf("expected map[string]any, got %T", res.Output())
		}
		if obj["greeting"] != "hi" {
			t.Errorf("greeting: got %v", obj["greeting"])
		}
	})
}

// Regression for ai-sdk #14281: invalid/non-object JSON in a tool-call
// input should be substituted with {} when building the response message
// so subsequent steps can re-serialize cleanly.
func TestBuildStepMessages_InvalidToolInputSubstitutedWithEmptyObject(t *testing.T) {
	tests := []struct {
		name  string
		input json.RawMessage
		want  string
	}{
		{"empty", json.RawMessage(""), `{}`},
		{"malformed", json.RawMessage(`{"k":`), `{}`},
		{"non-object array", json.RawMessage(`[1,2]`), `{}`},
		{"non-object string", json.RawMessage(`"hi"`), `{}`},
		{"valid object", json.RawMessage(`{"k":"v"}`), `{"k":"v"}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			msgs := buildStepMessages([]stream.Event{{Type: stream.EventToolCall, Data: stream.ToolCallEvent{ToolCallID: "c1"}}}, []stream.ToolCall{
				{ID: "c1", Name: "t", Input: tc.input},
			}, nil)
			if len(msgs) != 1 {
				t.Fatalf("expected 1 assistant message, got %d", len(msgs))
			}
			var got string
			for _, p := range msgs[0].Content.Parts {
				if tcp, ok := p.(message.ToolCallPart); ok {
					got = string(tcp.Input)
				}
			}
			if got != tc.want {
				t.Errorf("input = %q, want %q", got, tc.want)
			}
		})
	}
}

type recordingToolExecutor struct {
	responses map[string]tool.Response
	errors    map[string]error
	calls     []string
}

func (e *recordingToolExecutor) Execute(_ context.Context, req tool.Request) (tool.Response, error) {
	e.calls = append(e.calls, req.ToolName)
	if err := e.errors[req.ToolName]; err != nil {
		return tool.Response{}, err
	}
	if resp, ok := e.responses[req.ToolName]; ok {
		return resp, nil
	}
	return tool.Response{Output: req.ToolName}, nil
}

func (e *recordingToolExecutor) Tools() []tool.Info { return nil }

type markedFatalError struct {
	fatal bool
}

func (e markedFatalError) Error() string        { return "marked executor error" }
func (e markedFatalError) FatalToolError() bool { return e.fatal }

type classifiedExecutorDenial struct{}

func (classifiedExecutorDenial) Error() string            { return "permission rule denied execution" }
func (classifiedExecutorDenial) ToolDenialReason() string { return "rule denied" }

func TestExecuteTools_OrderedBatch(t *testing.T) {
	const wantSkippedReason = "This tool was not executed because an earlier tool call in the same ordered batch was denied by the user."

	toolCalls := []stream.ToolCall{
		{ID: "call-2", Name: "second", Input: json.RawMessage(`{"n":2}`)},
		{ID: "call-1", Name: "first", Input: json.RawMessage(`{"n":1}`)},
		{ID: "call-3", Name: "third", Input: json.RawMessage(`{"n":3}`)},
	}
	tests := []struct {
		name          string
		responses     map[string]tool.Response
		errors        map[string]error
		wantCalls     []string
		wantOutcomes  []string
		deniedReasons map[int]string
	}{
		{
			name:         "preserves model call order",
			wantCalls:    []string{"second", "first", "third"},
			wantOutcomes: []string{"success", "success", "success"},
		},
		{
			name:         "ordinary error continues to later calls",
			errors:       map[string]error{"first": errors.New("failed")},
			wantCalls:    []string{"second", "first", "third"},
			wantOutcomes: []string{"success", "error", "success"},
		},
		{
			name: "denied response skips ordered tail",
			responses: map[string]tool.Response{
				"first": {Denied: true, DeniedReason: "user refused first"},
			},
			wantCalls:    []string{"second", "first"},
			wantOutcomes: []string{"success", "denied", "denied"},
			deniedReasons: map[int]string{
				1: "user refused first",
				2: wantSkippedReason,
			},
		},
		{
			name: "wrapped denied error skips ordered tail",
			errors: map[string]error{
				"second": fmt.Errorf("permission check: %w", tool.DeniedError{Reason: "second denied"}),
			},
			wantCalls:    []string{"second"},
			wantOutcomes: []string{"denied", "denied", "denied"},
			deniedReasons: map[int]string{
				0: "second denied",
				1: wantSkippedReason,
				2: wantSkippedReason,
			},
		},
		{
			name: "generic denied error skips ordered tail",
			errors: map[string]error{
				"first": fmt.Errorf("permission check: %w", classifiedExecutorDenial{}),
			},
			wantCalls:    []string{"second", "first"},
			wantOutcomes: []string{"success", "denied", "denied"},
			deniedReasons: map[int]string{
				1: "rule denied",
				2: wantSkippedReason,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			executor := &recordingToolExecutor{responses: tt.responses, errors: tt.errors}
			results, err := executeTools(context.Background(), executor, toolCalls, stream.ToolCallExecutionSync, nil)
			if err != nil {
				t.Fatalf("executeTools() error = %v", err)
			}
			if got, want := strings.Join(executor.calls, ","), strings.Join(tt.wantCalls, ","); got != want {
				t.Errorf("executed calls = %q, want %q", got, want)
			}
			if len(results) != len(toolCalls) {
				t.Fatalf("len(results) = %d, want %d", len(results), len(toolCalls))
			}
			for i, result := range results {
				if result.ToolCallID != toolCalls[i].ID {
					t.Errorf("results[%d].ToolCallID = %q, want %q", i, result.ToolCallID, toolCalls[i].ID)
				}
				if got := message.ToolOutcome(result.Output); got != tt.wantOutcomes[i] {
					t.Errorf("results[%d] outcome = %q, want %q", i, got, tt.wantOutcomes[i])
				}
				if wantReason, ok := tt.deniedReasons[i]; ok {
					denied, ok := result.Output.(message.ExecutionDeniedOutput)
					if !ok {
						t.Errorf("results[%d].Output = %T, want ExecutionDeniedOutput", i, result.Output)
					} else if denied.Reason != wantReason {
						t.Errorf("results[%d] denial reason = %q, want %q", i, denied.Reason, wantReason)
					}
				}
			}
		})
	}
}

func TestExecuteTools_WrappedFatalError(t *testing.T) {
	tests := []struct {
		name        string
		fatal       bool
		wantErr     bool
		wantCalls   []string
		wantResults int
	}{
		{name: "true marker stops batch", fatal: true, wantErr: true, wantCalls: []string{"first"}},
		{name: "false marker is ordinary error", fatal: false, wantCalls: []string{"first", "second"}, wantResults: 2},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			executor := &recordingToolExecutor{errors: map[string]error{
				"first": fmt.Errorf("wrapped: %w", markedFatalError{fatal: tt.fatal}),
			}}
			results, err := executeTools(context.Background(), executor, []stream.ToolCall{
				{ID: "1", Name: "first"},
				{ID: "2", Name: "second"},
			}, stream.ToolCallExecutionSync, nil)
			if (err != nil) != tt.wantErr {
				t.Errorf("executeTools() error = %v, wantErr %v", err, tt.wantErr)
			}
			if got, want := strings.Join(executor.calls, ","), strings.Join(tt.wantCalls, ","); got != want {
				t.Errorf("executed calls = %q, want %q", got, want)
			}
			if len(results) != tt.wantResults {
				t.Errorf("len(results) = %d, want %d", len(results), tt.wantResults)
			}
		})
	}
}

type blockingToolExecutor struct {
	started chan string
	release <-chan struct{}
}

func (e *blockingToolExecutor) Execute(ctx context.Context, req tool.Request) (tool.Response, error) {
	e.started <- req.ToolName
	select {
	case <-e.release:
		return tool.Response{Output: req.ToolName}, nil
	case <-ctx.Done():
		return tool.Response{}, ctx.Err()
	}
}

func (*blockingToolExecutor) Tools() []tool.Info { return nil }

func TestExecuteTools_AsyncStartsTogetherAndPreservesResultOrder(t *testing.T) {
	release := make(chan struct{})
	executor := &blockingToolExecutor{
		started: make(chan string, 3),
		release: release,
	}
	toolCalls := []stream.ToolCall{
		{ID: "3", Name: "third"},
		{ID: "1", Name: "first"},
		{ID: "2", Name: "second"},
	}
	type execution struct {
		results []stream.ToolResultEvent
		err     error
	}
	done := make(chan execution, 1)
	go func() {
		results, err := executeTools(context.Background(), executor, toolCalls, stream.ToolCallExecutionAsync, nil)
		done <- execution{results: results, err: err}
	}()

	started := make(map[string]bool, len(toolCalls))
	for range toolCalls {
		started[<-executor.started] = true
	}
	for _, tc := range toolCalls {
		if !started[tc.Name] {
			t.Fatalf("tool %q did not start", tc.Name)
		}
	}
	close(release)

	outcome := <-done
	if outcome.err != nil {
		t.Fatal(outcome.err)
	}
	if len(outcome.results) != len(toolCalls) {
		t.Fatalf("len(results) = %d, want %d", len(outcome.results), len(toolCalls))
	}
	for i, result := range outcome.results {
		if result.ToolCallID != toolCalls[i].ID {
			t.Errorf("results[%d].ToolCallID = %q, want %q", i, result.ToolCallID, toolCalls[i].ID)
		}
	}
}

type fatalAndBlockingExecutor struct {
	started chan struct{}
	release <-chan struct{}
}

func (e *fatalAndBlockingExecutor) Execute(ctx context.Context, req tool.Request) (tool.Response, error) {
	if req.ToolName == "fatal" {
		return tool.Response{}, markedFatalError{fatal: true}
	}
	e.started <- struct{}{}
	select {
	case <-e.release:
		return tool.Response{Output: "completed"}, nil
	case <-ctx.Done():
		return tool.Response{}, ctx.Err()
	}
}

func (*fatalAndBlockingExecutor) Tools() []tool.Info { return nil }

func TestExecuteTools_AsyncRetainsSiblingResultAfterFatalError(t *testing.T) {
	release := make(chan struct{})
	executor := &fatalAndBlockingExecutor{
		started: make(chan struct{}, 1),
		release: release,
	}
	type execution struct {
		results []stream.ToolResultEvent
		err     error
	}
	done := make(chan execution, 1)
	go func() {
		results, err := executeTools(context.Background(), executor, []stream.ToolCall{
			{ID: "fatal-1", Name: "fatal"},
			{ID: "write-1", Name: "write"},
		}, stream.ToolCallExecutionAsync, nil)
		done <- execution{results: results, err: err}
	}()

	<-executor.started
	close(release)
	outcome := <-done
	if outcome.err == nil {
		t.Fatal("executeTools() error = nil, want fatal error")
	}
	if len(outcome.results) != 1 || outcome.results[0].ToolCallID != "write-1" {
		t.Fatalf("results = %#v, want completed write result", outcome.results)
	}
}

func TestResolveToolCallExecutionMode(t *testing.T) {
	tests := []struct {
		name    string
		mode    stream.ToolCallExecutionMode
		want    stream.ToolCallExecutionMode
		wantErr bool
	}{
		{name: "default is sync", want: stream.ToolCallExecutionSync},
		{name: "sync", mode: stream.ToolCallExecutionSync, want: stream.ToolCallExecutionSync},
		{name: "async", mode: stream.ToolCallExecutionAsync, want: stream.ToolCallExecutionAsync},
		{name: "invalid", mode: "parallel", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveToolCallExecutionMode(tt.mode)
			if (err != nil) != tt.wantErr {
				t.Fatalf("resolveToolCallExecutionMode() error = %v, wantErr %v", err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("resolveToolCallExecutionMode() = %q, want %q", got, tt.want)
			}
		})
	}
}
