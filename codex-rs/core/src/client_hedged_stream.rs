//! Race a delayed replacement against a slow response without delaying a healthy one.
//!
//! The original request streams to the caller unchanged until it produces a complete tool call,
//! answer, or compaction result, or until its waiting interval elapses. Only then does a
//! replacement start. From that point both candidates are buffered until one becomes ready, and
//! only the selected candidate's events continue to the caller.

use super::*;
use crate::client_common::SamplingEvent;
use crate::responses_retry::STREAM_IDLE_TIMEOUT_INCREMENT;
use codex_api::ResponseInterrupt;
use codex_protocol::models::MessagePhase;
use futures::future::BoxFuture;
use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

const MAX_BUFFERED_EVENTS: usize = 65_536;

type ReplacementRequest = BoxFuture<'static, Result<(ResponseStream, ReplacementState)>>;

struct ReplacementState {
    websocket: WebsocketSession,
    generation: u64,
    turn: ResponsesTurnState,
}

#[derive(Default)]
pub(super) struct HedgeState {
    started: AtomicBool,
    selected_replacement: StdMutex<Option<ReplacementState>>,
}

pub(super) struct Hedge {
    hedge_at: Option<tokio::time::Instant>,
    replacement: ReplacementRequest,
    selection_window: Duration,
    state: Arc<HedgeState>,
}

impl ModelClientSession {
    pub(crate) fn set_stream_retry_options(&mut self, timeout: Duration, remaining: u64) {
        self.stream_retry = Some((timeout, remaining > 0));
    }

    pub(crate) fn take_hedged_retry(&mut self) -> bool {
        let Some(hedge) = self.hedge.take() else {
            return false;
        };
        let selected = hedge
            .selected_replacement
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(selected) = selected {
            self.websocket_session = selected.websocket;
            self.websocket_generation = selected.generation;
            self.turn_state = selected.turn;
        }
        hedge.started.load(Ordering::Relaxed)
    }

    pub(crate) async fn open_model_response(
        &mut self,
        prompt: &Arc<Prompt>,
        model_info: &ModelInfo,
        session_telemetry: &SessionTelemetry,
        sampling: SamplingOptions,
        responses_metadata: &CodexResponsesMetadata,
        inference_trace: &InferenceTraceContext,
    ) -> Result<OpenedModelResponse> {
        self.take_hedged_retry();
        let options = self.stream_retry.take();
        let Some((interval, true)) = options else {
            return Box::pin(self.open_once(
                prompt,
                model_info,
                session_telemetry,
                sampling,
                responses_metadata,
                inference_trace,
                options.map(|(timeout, _)| timeout),
            ))
            .await;
        };

        let hedge_at = tokio::time::Instant::now().checked_add(interval);
        let selection_window = interval.saturating_add(STREAM_IDLE_TIMEOUT_INCREMENT);
        let mut original = Box::pin(self.open_once(
            prompt,
            model_info,
            session_telemetry,
            sampling.clone(),
            responses_metadata,
            inference_trace,
            Some(interval.saturating_add(selection_window)),
        ))
        .await?;

        // Share the turn's sticky routing token but start with independent HTTP and WebSocket
        // caches. Only a selected replacement transfers its transport state back to the caller.
        let mut replacement = ModelClientSession {
            client: self.client.clone(),
            websocket_session: WebsocketSession {
                auth_owner: self.websocket_session.auth_owner.clone(),
                ..Default::default()
            },
            websocket_generation: self.websocket_generation,
            turn_state: ResponsesTurnState {
                owner: self.turn_state.owner.clone(),
                token: Arc::clone(&self.turn_state.token),
                http: Default::default(),
            },
            stream_retry: None,
            hedge: None,
            cache_websocket_on_drop: false,
        };
        let prompt = Arc::clone(prompt);
        let model_info = model_info.clone();
        let session_telemetry = session_telemetry.clone();
        let responses_metadata = responses_metadata.clone();
        let inference_trace = inference_trace.clone();
        let replacement = Box::pin(async move {
            let stream = Box::pin(replacement.open_once(
                &prompt,
                &model_info,
                &session_telemetry,
                sampling,
                &responses_metadata,
                &inference_trace,
                Some(selection_window),
            ))
            .await?
            .into_raw_stream()?;
            Ok((
                stream,
                ReplacementState {
                    websocket: std::mem::take(&mut replacement.websocket_session),
                    generation: replacement.websocket_generation,
                    turn: std::mem::replace(
                        &mut replacement.turn_state,
                        ResponsesTurnState::new(None, None),
                    ),
                },
            ))
        });
        let state = Arc::new(HedgeState::default());
        self.hedge = Some(Arc::clone(&state));
        original.hedge = Some(Hedge {
            hedge_at,
            replacement,
            selection_window,
            state,
        });
        Ok(original)
    }
}

impl Hedge {
    pub(super) fn start(
        self,
        mut original: SamplingStream,
        delivery: ResponseDelivery,
    ) -> SamplingStream {
        let (tx_event, rx_event) = mpsc::channel(RESPONSE_STREAM_CHANNEL_CAPACITY);
        let (tx_interrupt, rx_interrupt) = oneshot::channel();
        let consumer_dropped = CancellationToken::new();
        let replacement_origin = Arc::new(OnceLock::new());
        let stream = SamplingStream {
            origin: std::mem::take(&mut original.origin),
            replacement_origin: Some(Arc::clone(&replacement_origin)),
            rx_event,
            interrupt: original.interrupt.is_some().then_some(tx_interrupt),
            consumer_dropped: consumer_dropped.clone(),
            settlement_started: Arc::clone(&delivery.settlement_started),
        };
        let driver = Driver {
            replacement_origin,
            tx_event,
            delivery,
            interrupt: Some(rx_interrupt),
            consumer_dropped,
        };
        tokio::spawn(driver.run(
            ResponseStream(original),
            self.hedge_at,
            self.replacement,
            self.selection_window,
            self.state,
        ));
        stream
    }
}

struct Buffered {
    stream: ResponseStream,
    buffered: VecDeque<ResponseEvent>,
}

impl Buffered {
    fn new(stream: ResponseStream) -> Self {
        Self {
            stream,
            buffered: VecDeque::new(),
        }
    }
}

struct Driver {
    replacement_origin: Arc<OnceLock<SamplingOrigin>>,
    tx_event: mpsc::Sender<SamplingEvent>,
    delivery: ResponseDelivery,
    interrupt: Option<oneshot::Receiver<ResponseInterrupt>>,
    consumer_dropped: CancellationToken,
}

enum Forwarded {
    Interrupt(Option<ResponseInterrupt>),
    Event(Option<Result<ResponseEvent>>),
}

enum Candidate {
    Original,
    Replacement,
}

enum Selection {
    Interrupt(Option<ResponseInterrupt>),
    Buffered(Candidate, Result<bool>),
    Connected(Result<(ResponseStream, ReplacementState)>),
    Expired,
}

impl Driver {
    async fn run(
        mut self,
        mut original: ResponseStream,
        hedge_at: Option<tokio::time::Instant>,
        replacement: ReplacementRequest,
        selection_window: Duration,
        state: Arc<HedgeState>,
    ) {
        if !self.forward(&mut original, hedge_at).await {
            return;
        }
        state.started.store(true, Ordering::Relaxed);
        tracing::warn!(
            ?selection_window,
            "starting a concurrent response request; retaining the original stream"
        );
        if let Some(mut winner) = self
            .select(original, replacement, selection_window, &state)
            .await
        {
            for item in winner.buffered {
                if !self.send(Ok(item)).await {
                    return;
                }
            }
            self.forward(&mut winner.stream, /*hedge_at*/ None).await;
        }
    }

    async fn send(&mut self, event: Result<ResponseEvent>) -> bool {
        if self.delivery.would_overflow(&event) {
            let error = CodexErr::Stream("sampling response exceeded event buffer limit".into());
            self.delivery.send_or_hold(Err(error), &self.tx_event).await;
            return false;
        }
        self.delivery.send_or_hold(event, &self.tx_event).await
    }

    /// Forwards `stream` to the consumer. Returns `true` only when `hedge_at` elapses before the
    /// stream produces a complete result; otherwise returns `false` once the stream or the
    /// consumer ends.
    async fn forward(
        &mut self,
        stream: &mut ResponseStream,
        mut hedge_at: Option<tokio::time::Instant>,
    ) -> bool {
        loop {
            let step = tokio::select! {
                biased;
                () = self.consumer_dropped.cancelled() => return false,
                interrupt = recv_interrupt(&mut self.interrupt) => Forwarded::Interrupt(interrupt),
                () = sleep_until(hedge_at) => return true,
                event = stream.next() => Forwarded::Event(event),
            };
            match step {
                Forwarded::Interrupt(None) => {}
                Forwarded::Interrupt(Some(interrupt)) => {
                    // The consumer is winding this response down; a replacement would not help.
                    hedge_at = None;
                    if let Some(sender) = stream.0.interrupt.take() {
                        let _ = sender.send(interrupt);
                    }
                }
                Forwarded::Event(None) => {
                    self.delivery.finish_eof(&self.tx_event).await;
                    return false;
                }
                Forwarded::Event(Some(event)) => {
                    // A complete result or a failure settles the request without a replacement.
                    if !matches!(&event, Ok(event) if !is_complete(event)) {
                        hedge_at = None;
                    }
                    if !self.send(event).await {
                        return false;
                    }
                }
            }
        }
    }

    /// Buffers both candidates until one produces a complete result, and returns it with its
    /// buffered events. Returning drops the other candidate, which cancels it.
    async fn select(
        &mut self,
        original: ResponseStream,
        replacement_request: ReplacementRequest,
        selection_window: Duration,
        state: &HedgeState,
    ) -> Option<Buffered> {
        let mut original = Some(Buffered::new(original));
        let mut replacement_request = Some(replacement_request);
        let mut replacement = None;
        let mut replacement_session = None;
        let mut pending_interrupt = None;
        // Bound the whole selection window even if a stalled provider sends only heartbeats or
        // reasoning.
        let deadline = tokio::time::sleep(selection_window);
        tokio::pin!(deadline);
        loop {
            let step = tokio::select! {
                () = self.consumer_dropped.cancelled() => return None,
                interrupt = recv_interrupt(&mut self.interrupt) => Selection::Interrupt(interrupt),
                ready = buffer_next(original.as_mut()) => {
                    Selection::Buffered(Candidate::Original, ready)
                }
                ready = buffer_next(replacement.as_mut()) => {
                    Selection::Buffered(Candidate::Replacement, ready)
                }
                result = connect(&mut replacement_request) => Selection::Connected(result),
                () = &mut deadline => Selection::Expired,
            };
            let error = match step {
                Selection::Interrupt(None) | Selection::Buffered(_, Ok(false)) => continue,
                Selection::Interrupt(Some(interrupt)) => {
                    // The consumer is winding this response down: stop the race and keep the
                    // original, whose earlier events it has already seen.
                    if let Some(mut original) = original.take() {
                        if let Some(sender) = original.stream.0.interrupt.take() {
                            let _ = sender.send(interrupt);
                        }
                        return Some(original);
                    }
                    pending_interrupt = Some(interrupt);
                    continue;
                }
                Selection::Buffered(Candidate::Original, Ok(true)) => return original,
                Selection::Buffered(Candidate::Replacement, Ok(true)) => {
                    *state
                        .selected_replacement
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        replacement_session.take();
                    let mut winner = replacement?;
                    let _ = self
                        .replacement_origin
                        .set(std::mem::take(&mut winner.stream.0.origin));
                    if let Some(interrupt) = pending_interrupt
                        && let Some(sender) = winner.stream.0.interrupt.take()
                    {
                        let _ = sender.send(interrupt);
                    }
                    return Some(winner);
                }
                Selection::Connected(Ok((stream, session))) => {
                    replacement = Some(Buffered::new(stream));
                    replacement_session = Some(session);
                    continue;
                }
                Selection::Buffered(Candidate::Original, Err(error)) => {
                    original = None;
                    error
                }
                Selection::Buffered(Candidate::Replacement, Err(error))
                | Selection::Connected(Err(error)) => {
                    replacement = None;
                    error
                }
                Selection::Expired => {
                    let error =
                        CodexErr::Stream("timed out waiting for a complete response item".into());
                    let _ = self.send(Err(error)).await;
                    return None;
                }
            };
            // A failed candidate leaves the other eligible; report only when neither remains.
            if original.is_some() || replacement.is_some() || replacement_request.is_some() {
                continue;
            }
            let _ = self.send(Err(error)).await;
            return None;
        }
    }
}

async fn recv_interrupt(
    receiver: &mut Option<oneshot::Receiver<ResponseInterrupt>>,
) -> Option<ResponseInterrupt> {
    let Some(pending) = receiver else {
        return std::future::pending().await;
    };
    let interrupt = pending.await.ok();
    *receiver = None;
    interrupt
}

async fn sleep_until(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

async fn connect(
    request: &mut Option<ReplacementRequest>,
) -> Result<(ResponseStream, ReplacementState)> {
    let Some(pending) = request else {
        return std::future::pending().await;
    };
    let result = pending.await;
    *request = None;
    result
}

/// Buffers the candidate's next event and reports whether it completes a usable result.
async fn buffer_next(candidate: Option<&mut Buffered>) -> Result<bool> {
    let Some(stream) = candidate else {
        return std::future::pending().await;
    };
    // Read the transport directly: `buffered` holds this candidate's undelivered events.
    match stream.stream.next().await {
        Some(Ok(event)) => {
            let ready = is_complete(&event);
            stream.buffered.push_back(event);
            if !ready && stream.buffered.len() >= MAX_BUFFERED_EVENTS {
                return Err(CodexErr::Stream(
                    "response candidate buffer limit exceeded".into(),
                ));
            }
            Ok(ready)
        }
        Some(Err(error)) => Err(error),
        None => Err(CodexErr::Stream(
            "stream closed before a complete response item".into(),
        )),
    }
}

/// Whether `event` selects its stream: a complete tool call, final answer, or compaction result,
/// or a terminal response so the caller's existing empty-final-answer recovery still applies.
fn is_complete(event: &ResponseEvent) -> bool {
    match event {
        ResponseEvent::OutputItemDone(item) => match item {
            ResponseItem::Message {
                role,
                content,
                phase,
                ..
            } => {
                role == "assistant"
                    && !content.is_empty()
                    && matches!(phase, None | Some(MessagePhase::FinalAnswer))
            }
            ResponseItem::AgentMessage { .. }
            | ResponseItem::LocalShellCall { .. }
            | ResponseItem::FunctionCall { .. }
            | ResponseItem::CustomToolCall { .. }
            | ResponseItem::ToolSearchCall { .. }
            | ResponseItem::WebSearchCall { .. }
            | ResponseItem::ImageGenerationCall { .. }
            | ResponseItem::Compaction { .. }
            | ResponseItem::ContextCompaction { .. } => true,
            ResponseItem::AdditionalTools { .. }
            | ResponseItem::Reasoning { .. }
            | ResponseItem::FunctionCallOutput { .. }
            | ResponseItem::CustomToolCallOutput { .. }
            | ResponseItem::ToolSearchOutput { .. }
            | ResponseItem::ConfigurationUpdate { .. }
            | ResponseItem::CompactionTrigger { .. }
            | ResponseItem::Other => false,
        },
        ResponseEvent::Completed { .. } => true,
        ResponseEvent::Created { .. }
        | ResponseEvent::SafetyBuffering(_)
        | ResponseEvent::OutputItemAdded(_)
        | ResponseEvent::ServerModel(_)
        | ResponseEvent::ModelVerifications(_)
        | ResponseEvent::TurnModerationMetadata(_)
        | ResponseEvent::GuardianAssessment(_)
        | ResponseEvent::ServerReasoningIncluded(_)
        | ResponseEvent::OutputTextDelta(_)
        | ResponseEvent::ToolCallInputDelta { .. }
        | ResponseEvent::ReasoningSummaryDelta { .. }
        | ResponseEvent::ReasoningSummaryDone { .. }
        | ResponseEvent::ReasoningContentDelta { .. }
        | ResponseEvent::ReasoningSummaryPartAdded { .. }
        | ResponseEvent::RateLimits(_)
        | ResponseEvent::ModelsEtag(_) => false,
    }
}

#[cfg(test)]
#[path = "client_hedged_stream_tests.rs"]
mod tests;
