import { DatabaseService, ChatService } from '$lib/services';
import { conversationsStore } from '$lib/stores/conversations.svelte';
import { config } from '$lib/stores/settings.svelte';
import { contextSize, isRouterMode } from '$lib/stores/server.svelte';
import {
	selectedModelName,
	modelsStore,
	selectedModelContextSize
} from '$lib/stores/models.svelte';
import {
	normalizeModelName,
	filterByLeafNodeId,
	findDescendantMessages,
	findLeafNode
} from '$lib/utils';
import {
	IMAGE_TOOL_NAME,
	buildImageTool,
	parseImageToolCall,
	parseImageToolCalls,
	runImageToolCall,
	type ImageToolCall
} from '$lib/services/image-tool';
import {
	VIDEO_TOOL_NAME,
	buildVideoTool,
	parseVideoToolCall,
	parseVideoToolCalls,
	runVideoToolCall,
	type VideoToolCall
} from '$lib/services/video-tool';
import { AttachmentType } from '$lib/enums';
import { compactForRequest } from '$lib/services/context-compaction';
import { imageStore } from '$lib/stores/image-generation.svelte';
import { videoStore } from '$lib/stores/video-generation.svelte';
import type { RenderedArtifact } from '$lib/services/video-keyframes';
import {
	DEFAULT_AGENT_CEILING,
	buildReflectMessages,
	decideNextStep,
	initAgentState,
	parseAgentReport,
	serializeAgentState,
	stripAgentBlocks,
	stripHermesToolCallLeak,
	withAgentProtocol,
	withCheck,
	withStop,
	withToolCalls,
	withBatch,
	withToolResult,
	type AgentMedia,
	type AgentRunState,
	type AgentToolResult
} from '$lib/services/agent-loop';
import { parseChatCommand, chatCommandHelp } from '$lib/services/chat-commands';
import { SvelteMap } from 'svelte/reactivity';
import { DEFAULT_CONTEXT } from '$lib/constants/default-context';
import { SYSTEM_MESSAGE_PLACEHOLDER } from '$lib/constants/ui';

/**
 * chatStore - Active AI interaction and streaming state management
 *
 * **Terminology - Chat vs Conversation:**
 * - **Chat**: The active interaction space with the Chat Completions API. Represents the
 *   real-time streaming session, loading states, and UI visualization of AI communication.
 *   A "chat" is ephemeral - it exists only while the user is actively interacting with the AI.
 * - **Conversation**: The persistent database entity storing all messages and metadata.
 *   Managed by conversationsStore, conversations persist across sessions and page reloads.
 *
 * This store manages all active AI interactions including real-time streaming, response
 * generation, and per-chat loading states. It handles the runtime layer between UI and
 * AI backend, supporting concurrent streaming across multiple conversations.
 *
 * **Architecture & Relationships:**
 * - **chatStore** (this class): Active AI session and streaming management
 *   - Manages real-time AI response streaming via ChatService
 *   - Tracks per-chat loading and streaming states for concurrent sessions
 *   - Handles message operations (send, edit, regenerate, branch)
 *   - Coordinates with conversationsStore for persistence
 *
 * - **conversationsStore**: Provides conversation data and message arrays for chat context
 * - **ChatService**: Low-level API communication with llama.cpp server
 * - **DatabaseService**: Message persistence and retrieval
 *
 * **Key Features:**
 * - **AI Streaming**: Real-time token streaming with abort support
 * - **Concurrent Chats**: Independent loading/streaming states per conversation
 * - **Message Branching**: Edit, regenerate, and branch conversation trees
 * - **Error Handling**: Timeout and server error recovery with user feedback
 * - **Graceful Stop**: Save partial responses when stopping generation
 *
 * **State Management:**
 * - Global `isLoading` and `currentResponse` for active chat UI
 * - `chatLoadingStates` Map for per-conversation streaming tracking
 * - `chatStreamingStates` Map for per-conversation streaming content
 * - `processingStates` Map for per-conversation processing state (timing/context info)
 * - Automatic state sync when switching between conversations
 */
class ChatStore {
	// ─────────────────────────────────────────────────────────────────────────────
	// State
	// ─────────────────────────────────────────────────────────────────────────────

	activeProcessingState = $state<ApiProcessingState | null>(null);
	currentResponse = $state('');
	errorDialogState = $state<{
		type: 'timeout' | 'server';
		message: string;
		contextInfo?: { n_prompt_tokens: number; n_ctx: number };
	} | null>(null);
	isLoading = $state(false);
	chatLoadingStates = new SvelteMap<string, boolean>();
	chatStreamingStates = new SvelteMap<string, { response: string; messageId: string }>();
	private abortControllers = new SvelteMap<string, AbortController>();
	private processingStates = new SvelteMap<string, ApiProcessingState | null>();
	private activeConversationId = $state<string | null>(null);
	private isStreamingActive = $state(false);
	private isEditModeActive = $state(false);
	private addFilesHandler: ((files: File[]) => void) | null = $state(null);
	pendingEditMessageId = $state<string | null>(null);
	/**
	 * What the last request had to compact away, per conversation. The stored
	 * transcript is untouched; this is only what the MODEL was shown.
	 */
	/**
	 * Conversation that currently owns a server-side render started by a chat
	 * tool, and which kind. Stop needs it: aborting the SSE stream leaves the
	 * render running on the server, which is what "impossible to stop a
	 * generation halfway through" was.
	 */
	private toolRenderOwner = $state<{ convId: string; kind: 'image' | 'video' } | null>(null);
	/**
	 * Conversations whose agent loop has been told to stop. Aborting the
	 * controller is not enough: getOrCreateAbortController replaces an aborted
	 * controller with a fresh one, so the next iteration would start clean and
	 * carry on past the Stop the user pressed.
	 */
	private agentLoopCancelled = new SvelteMap<string, boolean>();
	/** What a slash command has to say, per conversation. Cleared on the next send. */
	commandNotices = new SvelteMap<string, string>();
	compactionNotices = new SvelteMap<
		string,
		{ summarized: number; kept: number; estimatedTokens: number; budget: number }
	>();
	// Draft preservation for navigation (e.g., when adding system prompt from welcome page)
	private _pendingDraftMessage = $state<string>('');
	private _pendingDraftFiles = $state<ChatUploadedFile[]>([]);

	// ─────────────────────────────────────────────────────────────────────────────
	// Loading State
	// ─────────────────────────────────────────────────────────────────────────────

	private setChatLoading(convId: string, loading: boolean): void {
		if (loading) {
			this.chatLoadingStates.set(convId, true);
			if (conversationsStore.activeConversation?.id === convId) this.isLoading = true;
		} else {
			this.chatLoadingStates.delete(convId);
			if (conversationsStore.activeConversation?.id === convId) this.isLoading = false;
		}
	}

	private isChatLoading(convId: string): boolean {
		return this.chatLoadingStates.get(convId) || false;
	}

	private setChatStreaming(convId: string, response: string, messageId: string): void {
		this.chatStreamingStates.set(convId, { response, messageId });
		if (conversationsStore.activeConversation?.id === convId) this.currentResponse = response;
	}

	private clearChatStreaming(convId: string): void {
		this.chatStreamingStates.delete(convId);
		if (conversationsStore.activeConversation?.id === convId) this.currentResponse = '';
	}

	private getChatStreaming(convId: string): { response: string; messageId: string } | undefined {
		return this.chatStreamingStates.get(convId);
	}

	syncLoadingStateForChat(convId: string): void {
		this.isLoading = this.isChatLoading(convId);
		const streamingState = this.getChatStreaming(convId);
		this.currentResponse = streamingState?.response || '';
		this.isStreamingActive = streamingState !== undefined;
		this.setActiveProcessingConversation(convId);

		// Sync streaming content to activeMessages so UI displays current content
		if (streamingState?.response && streamingState?.messageId) {
			const idx = conversationsStore.findMessageIndex(streamingState.messageId);
			if (idx !== -1) {
				conversationsStore.updateMessageAtIndex(idx, { content: streamingState.response });
			}
		}
	}

	/**
	 * Clears global UI state without affecting background streaming.
	 * Used when navigating to empty/new chat while other chats stream in background.
	 */
	clearUIState(): void {
		this.isLoading = false;
		this.currentResponse = '';
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Processing State
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Set the active conversation for statistics display
	 */
	setActiveProcessingConversation(conversationId: string | null): void {
		this.activeConversationId = conversationId;

		if (conversationId) {
			this.activeProcessingState = this.processingStates.get(conversationId) || null;
		} else {
			this.activeProcessingState = null;
		}
	}

	/**
	 * Get processing state for a specific conversation
	 */
	getProcessingState(conversationId: string): ApiProcessingState | null {
		return this.processingStates.get(conversationId) || null;
	}

	/**
	 * Clear processing state for a specific conversation
	 */
	clearProcessingState(conversationId: string): void {
		this.processingStates.delete(conversationId);

		if (conversationId === this.activeConversationId) {
			this.activeProcessingState = null;
		}
	}

	/**
	 * Get the current processing state for the active conversation (reactive)
	 * Returns the direct reactive state for UI binding
	 */
	getActiveProcessingState(): ApiProcessingState | null {
		return this.activeProcessingState;
	}

	/**
	 * Updates processing state with timing data from streaming response
	 */
	updateProcessingStateFromTimings(
		timingData: {
			prompt_n: number;
			prompt_ms?: number;
			predicted_n: number;
			predicted_per_second: number;
			cache_n: number;
			prompt_progress?: ChatMessagePromptProgress;
		},
		conversationId?: string
	): void {
		const processingState = this.parseTimingData(timingData);

		if (processingState === null) {
			console.warn('Failed to parse timing data - skipping update');
			return;
		}

		const targetId = conversationId || this.activeConversationId;
		if (targetId) {
			this.processingStates.set(targetId, processingState);

			if (targetId === this.activeConversationId) {
				this.activeProcessingState = processingState;
			}
		}
	}

	/**
	 * Get current processing state (sync version for reactive access)
	 */
	getCurrentProcessingStateSync(): ApiProcessingState | null {
		return this.activeProcessingState;
	}

	/**
	 * Restore processing state from last assistant message timings
	 * Call this when keepStatsVisible is enabled and we need to show last known stats
	 */
	restoreProcessingStateFromMessages(messages: DatabaseMessage[], conversationId: string): void {
		for (let i = messages.length - 1; i >= 0; i--) {
			const message = messages[i];
			if (message.role === 'assistant' && message.timings) {
				const restoredState = this.parseTimingData({
					prompt_n: message.timings.prompt_n || 0,
					prompt_ms: message.timings.prompt_ms,
					predicted_n: message.timings.predicted_n || 0,
					predicted_per_second:
						message.timings.predicted_n && message.timings.predicted_ms
							? (message.timings.predicted_n / message.timings.predicted_ms) * 1000
							: 0,
					cache_n: message.timings.cache_n || 0
				});

				if (restoredState) {
					this.processingStates.set(conversationId, restoredState);

					if (conversationId === this.activeConversationId) {
						this.activeProcessingState = restoredState;
					}

					return;
				}
			}
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Streaming
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Start streaming session tracking
	 */
	startStreaming(): void {
		this.isStreamingActive = true;
	}

	/**
	 * Stop streaming session tracking
	 */
	stopStreaming(): void {
		this.isStreamingActive = false;
	}

	/**
	 * Check if currently in a streaming session
	 */
	isStreaming(): boolean {
		return this.isStreamingActive;
	}

	private getContextTotal(): number {
		const activeState = this.getActiveProcessingState();

		if (activeState && activeState.contextTotal > 0) {
			return activeState.contextTotal;
		}

		if (isRouterMode()) {
			const modelContextSize = selectedModelContextSize();
			if (modelContextSize && modelContextSize > 0) {
				return modelContextSize;
			}
		}

		const propsContextSize = contextSize();
		if (propsContextSize && propsContextSize > 0) {
			return propsContextSize;
		}

		return DEFAULT_CONTEXT;
	}

	private parseTimingData(timingData: Record<string, unknown>): ApiProcessingState | null {
		const promptTokens = (timingData.prompt_n as number) || 0;
		const promptMs = (timingData.prompt_ms as number) || undefined;
		const predictedTokens = (timingData.predicted_n as number) || 0;
		const tokensPerSecond = (timingData.predicted_per_second as number) || 0;
		const cacheTokens = (timingData.cache_n as number) || 0;
		const promptProgress = timingData.prompt_progress as
			| {
					total: number;
					cache: number;
					processed: number;
					time_ms: number;
			  }
			| undefined;

		const contextTotal = this.getContextTotal();
		const currentConfig = config();
		const outputTokensMax = currentConfig.max_tokens || -1;

		// Note: for timings data, the n_prompt does NOT include cache tokens
		const contextUsed = promptTokens + cacheTokens + predictedTokens;
		const outputTokensUsed = predictedTokens;

		// Note: for prompt progress, the "processed" DOES include cache tokens
		// we need to exclude them to get the real prompt tokens processed count
		const progressCache = promptProgress?.cache || 0;
		const progressActualDone = (promptProgress?.processed ?? 0) - progressCache;
		const progressActualTotal = (promptProgress?.total ?? 0) - progressCache;
		const progressPercent = promptProgress
			? Math.round((progressActualDone / progressActualTotal) * 100)
			: undefined;

		return {
			status: predictedTokens > 0 ? 'generating' : promptProgress ? 'preparing' : 'idle',
			tokensDecoded: predictedTokens,
			tokensRemaining: outputTokensMax - predictedTokens,
			contextUsed,
			contextTotal,
			outputTokensUsed,
			outputTokensMax,
			hasNextToken: predictedTokens > 0,
			tokensPerSecond,
			temperature: currentConfig.temperature ?? 0.8,
			topP: currentConfig.top_p ?? 0.95,
			speculative: false,
			progressPercent,
			promptProgress,
			promptTokens,
			promptMs,
			cacheTokens
		};
	}

	/**
	 * Gets the model used in a conversation based on the latest assistant message.
	 * Returns the model from the most recent assistant message that has a model field set.
	 *
	 * @param messages - Array of messages to search through
	 * @returns The model name or null if no model found
	 */
	getConversationModel(messages: DatabaseMessage[]): string | null {
		// Search backwards through messages to find most recent assistant message with model
		for (let i = messages.length - 1; i >= 0; i--) {
			const message = messages[i];
			if (message.role === 'assistant' && message.model) {
				return message.model;
			}
		}
		return null;
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Error Handling
	// ─────────────────────────────────────────────────────────────────────────────

	private isAbortError(error: unknown): boolean {
		return error instanceof Error && (error.name === 'AbortError' || error instanceof DOMException);
	}

	private showErrorDialog(
		type: 'timeout' | 'server',
		message: string,
		contextInfo?: { n_prompt_tokens: number; n_ctx: number }
	): void {
		this.errorDialogState = { type, message, contextInfo };
	}

	dismissErrorDialog(): void {
		this.errorDialogState = null;
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Message Operations
	// ─────────────────────────────────────────────────────────────────────────────

	/**
	 * Finds a message by ID and optionally validates its role.
	 * Returns message and index, or null if not found or role doesn't match.
	 */
	private getMessageByIdWithRole(
		messageId: string,
		expectedRole?: ChatRole
	): { message: DatabaseMessage; index: number } | null {
		const index = conversationsStore.findMessageIndex(messageId);
		if (index === -1) return null;

		const message = conversationsStore.activeMessages[index];
		if (expectedRole && message.role !== expectedRole) return null;

		return { message, index };
	}

	async addMessage(
		role: ChatRole,
		content: string,
		type: ChatMessageType = 'text',
		parent: string = '-1',
		extras?: DatabaseMessageExtra[],
		onStored?: () => void | Promise<void>
	): Promise<DatabaseMessage | null> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) {
			console.error('No active conversation when trying to add message');
			return null;
		}

		try {
			let parentId: string | null = null;

			if (parent === '-1') {
				const activeMessages = conversationsStore.activeMessages;
				if (activeMessages.length > 0) {
					parentId = activeMessages[activeMessages.length - 1].id;
				} else {
					const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
					const rootMessage = allMessages.find((m) => m.parent === null && m.type === 'root');
					if (!rootMessage) {
						parentId = await DatabaseService.createRootMessage(activeConv.id);
					} else {
						parentId = rootMessage.id;
					}
				}
			} else {
				parentId = parent;
			}

			const message = await DatabaseService.createMessageBranch(
				{
					convId: activeConv.id,
					role,
					content,
					type,
					timestamp: Date.now(),
					thinking: '',
					toolCalls: '',
					children: [],
					extra: extras
				},
				parentId
			);

			await onStored?.();
			if (conversationsStore.activeConversation?.id === activeConv.id) {
				conversationsStore.addMessageToActive(message);
			}
			await DatabaseService.updateCurrentNode(activeConv.id, message.id);
			if (conversationsStore.activeConversation?.id === activeConv.id) {
				conversationsStore.activeConversation.currNode = message.id;
				conversationsStore.updateConversationTimestamp();
			}

			return message;
		} catch (error) {
			console.error('Failed to add message:', error);
			return null;
		}
	}

	/**
	 * Adds a system message at the top of a conversation and triggers edit mode.
	 * The system message is inserted between root and the first message of the active branch.
	 * Creates a new conversation if one doesn't exist.
	 */
	async addSystemPrompt(): Promise<void> {
		let activeConv = conversationsStore.activeConversation;

		// Create conversation if needed
		if (!activeConv) {
			await conversationsStore.createConversation();
			activeConv = conversationsStore.activeConversation;
		}
		if (!activeConv) return;

		try {
			// Get all messages to find the root
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const rootMessage = allMessages.find((m) => m.type === 'root' && m.parent === null);
			let rootId: string;

			// Create root message if it doesn't exist
			if (!rootMessage) {
				rootId = await DatabaseService.createRootMessage(activeConv.id);
			} else {
				rootId = rootMessage.id;
			}

			// Check if there's already a system message as root's child
			const existingSystemMessage = allMessages.find(
				(m) => m.role === 'system' && m.parent === rootId
			);

			if (existingSystemMessage) {
				// If system message exists, just trigger edit mode on it
				this.pendingEditMessageId = existingSystemMessage.id;

				// Make sure it's in active messages at the beginning
				if (!conversationsStore.activeMessages.some((m) => m.id === existingSystemMessage.id)) {
					conversationsStore.activeMessages.unshift(existingSystemMessage);
				}
				return;
			}

			// Find the first message of the active branch (child of root that's in activeMessages)
			const activeMessages = conversationsStore.activeMessages;
			const firstActiveMessage = activeMessages.find((m) => m.parent === rootId);

			// Create new system message with placeholder content (will be edited by user)
			const systemMessage = await DatabaseService.createSystemMessage(
				activeConv.id,
				SYSTEM_MESSAGE_PLACEHOLDER,
				rootId
			);

			// If there's a first message in the active branch, re-parent it to the system message
			if (firstActiveMessage) {
				// Update the first message's parent to be the system message
				await DatabaseService.updateMessage(firstActiveMessage.id, {
					parent: systemMessage.id
				});

				// Update the system message's children to include the first message
				await DatabaseService.updateMessage(systemMessage.id, {
					children: [firstActiveMessage.id]
				});

				// Remove first message from root's children
				const updatedRootChildren = rootMessage
					? rootMessage.children.filter((id: string) => id !== firstActiveMessage.id)
					: [];
				// Note: system message was already added to root's children by createSystemMessage
				await DatabaseService.updateMessage(rootId, {
					children: [
						...updatedRootChildren.filter((id: string) => id !== systemMessage.id),
						systemMessage.id
					]
				});

				// Update local state
				const firstMsgIndex = conversationsStore.findMessageIndex(firstActiveMessage.id);
				if (firstMsgIndex !== -1) {
					conversationsStore.updateMessageAtIndex(firstMsgIndex, { parent: systemMessage.id });
				}
			}

			// Add system message to active messages at the beginning
			conversationsStore.activeMessages.unshift(systemMessage);

			// Set pending edit message ID to trigger edit mode
			this.pendingEditMessageId = systemMessage.id;

			conversationsStore.updateConversationTimestamp();
		} catch (error) {
			console.error('Failed to add system prompt:', error);
		}
	}

	/**
	 * Removes a system message placeholder without deleting its children.
	 * Re-parents children back to the root message.
	 * If this is a new empty conversation (only root + system placeholder), deletes the entire conversation.
	 * @returns true if the entire conversation was deleted, false otherwise
	 */
	async removeSystemPromptPlaceholder(messageId: string): Promise<boolean> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) return false;

		try {
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const systemMessage = allMessages.find((m) => m.id === messageId);
			if (!systemMessage || systemMessage.role !== 'system') return false;

			const rootMessage = allMessages.find((m) => m.type === 'root' && m.parent === null);
			if (!rootMessage) return false;

			// Check if this is a new empty conversation (only root + system placeholder)
			const isEmptyConversation = allMessages.length === 2 && systemMessage.children.length === 0;

			if (isEmptyConversation) {
				// Delete the entire conversation
				await conversationsStore.deleteConversation(activeConv.id);
				return true;
			}

			// Re-parent system message's children to root
			for (const childId of systemMessage.children) {
				await DatabaseService.updateMessage(childId, { parent: rootMessage.id });

				// Update local state
				const childIndex = conversationsStore.findMessageIndex(childId);
				if (childIndex !== -1) {
					conversationsStore.updateMessageAtIndex(childIndex, { parent: rootMessage.id });
				}
			}

			// Update root's children: remove system message, add system's children
			const newRootChildren = [
				...rootMessage.children.filter((id: string) => id !== messageId),
				...systemMessage.children
			];
			await DatabaseService.updateMessage(rootMessage.id, { children: newRootChildren });

			// Delete the system message (without cascade)
			await DatabaseService.deleteMessage(messageId);

			// Remove from active messages
			const systemIndex = conversationsStore.findMessageIndex(messageId);
			if (systemIndex !== -1) {
				conversationsStore.activeMessages.splice(systemIndex, 1);
			}

			conversationsStore.updateConversationTimestamp();
			return false;
		} catch (error) {
			console.error('Failed to remove system prompt placeholder:', error);
			return false;
		}
	}

	private async createAssistantMessage(parentId?: string): Promise<DatabaseMessage | null> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) return null;

		return await DatabaseService.createMessageBranch(
			{
				convId: activeConv.id,
				type: 'text',
				role: 'assistant',
				content: '',
				timestamp: Date.now(),
				thinking: '',
				toolCalls: '',
				children: [],
				model: null
			},
			parentId || null
		);
	}

	/**
	 * ONE IMAGE PER TURN, BY CONSTRUCTION.
	 *
	 * The assistant message that asked for the picture is the same message that
	 * ends up carrying it: the PNG is attached to it as a normal image extra
	 * (the shape an uploaded image already uses, so it renders, persists and
	 * survives a reload with no new storage), and the model's one-line
	 * acknowledgement is streamed into its content. Nothing new is written to
	 * the conversation tree -- no `tool` row, no second assistant row -- so a
	 * transcript recorded before this feature existed still replays.
	 *
	 * The assistant/tool pair the follow-up turn needs is synthesised in
	 * memory and thrown away. The follow-up is sent WITHOUT tools, which is
	 * what bounds this at one render per turn.
	 */
	private async runImageTool(
		call: ImageToolCall,
		priorMessages: (DatabaseMessage | ApiChatMessageData)[],
		assistantMessage: DatabaseMessage,
		toolCallsJson: string,
		existingContent: string,
		media: AgentMedia = { images: false },
		needGoal = false
	): Promise<{ result: AgentToolResult; reflectContent: string }> {
		const indexOf = () => conversationsStore.findMessageIndex(assistantMessage.id);

		this.toolRenderOwner = { convId: assistantMessage.convId, kind: 'image' };
		const result = await runImageToolCall(call, {
			model: modelsStore.imageToolModel,
			lora: modelsStore.imageToolLora,
			scale: modelsStore.imageToolLoraScale
		});

		if (result.imageDataUrl) {
			// EXTRAS ACCUMULATE, they no longer replace. A turn may now draw
			// several pictures, look at them, and hand the good ones to
			// generate_video as keyframes; replacing would leave only the last.
			// The LABEL becomes the file name, which is what the keyframe list
			// matches on.
			const existing = conversationsStore.activeMessages[indexOf()]?.extra ?? [];
			const named =
				call.label?.trim() ||
				call.prompt.slice(0, 60).replace(/[^\w .-]+/g, ' ').trim() ||
				'image';
			const extra: DatabaseMessageExtra[] = [
				...existing,
				{
					type: AttachmentType.IMAGE,
					name: `${named}.png`,
					base64Url: result.imageDataUrl
				}
			];
			await DatabaseService.updateMessage(assistantMessage.id, { extra });
			conversationsStore.updateMessageAtIndex(indexOf(), { extra });
		}

		this.toolRenderOwner = null;

		const agentResult: AgentToolResult = {
			toolContent: result.toolContent,
			...(result.imageDataUrl ? { artifactDataUrl: result.imageDataUrl } : {}),
			toolName: IMAGE_TOOL_NAME
		};

		const abortController = this.getOrCreateAbortController(assistantMessage.convId);
		if (abortController.signal.aborted) return { result: agentResult, reflectContent: '' };

		// A FAILED RENDER STILL GETS THE FOLLOW-UP TURN: the tool result carries
		// the server's own refusal, and the model relaying it is the only way
		// the user hears why no picture arrived.
		//
		// THE PICTURE RIDES ALONG. buildReflectMessages appends the artifact as a
		// user turn, which is the whole reason the model can judge what it drew:
		// `priorMessages` is the transcript from BEFORE this assistant message,
		// so the render it just attached was never in the request.
		const followUp = buildReflectMessages(
			priorMessages,
			call,
			agentResult,
			toolCallsJson,
			media,
			needGoal
		);

		// THE TOOL DEFINITIONS STAY; `tool_choice: 'none'` IS WHAT BOUNDS THIS.
		//
		// Observed against live models. Drop
		// `tools` from the follow-up and gemma-4-26B stops answering and starts
		// emitting a hallucinated `{"action": "dalle.text2im", ...}` block
		// instead -- its template needs the tool definitions it was given in the
		// turn it is being shown the result of, and without them the tool
		// messages render as something it free-associates from. Keeping `tools`
		// alone is not enough (gemma does the same thing); `tool_choice: 'none'`
		// keeps the definitions in the prompt AND forbids a second call, which
		// is both the fix and the thing that bounds this at one image per turn.
		// Qwen3-8B is happy either way; gemma is the one that fails.
		const options = this.getApiOptions();
		options.tool_choice = 'none';

		let streamed = '';
		// THE MACHINERY NEVER REACHES THE TRANSCRIPT. The judge speaks in fenced
		// agent blocks and a Hermes model under `tool_choice: none` emits its
		// tool call as visible text; both are stripped before the content is
		// shown or stored, and the raw text is kept only for the state machine.
		const write = (text: string) => {
			const visible = stripAgentBlocks(stripHermesToolCallLeak(text));
			const content = existingContent ? `${existingContent}\n\n${visible}` : visible;
			this.setChatStreaming(assistantMessage.convId, content, assistantMessage.id);
			conversationsStore.updateMessageAtIndex(indexOf(), { content });
			return content;
		};

		try {
			await ChatService.sendMessage(
				followUp,
				{
					...options,
					onChunk: (chunk: string) => {
						streamed += chunk;
						write(streamed);
					},
					onComplete: async (finalContent?: string) => {
						streamed = finalContent || streamed;
						const content = write(streamed);
						await DatabaseService.updateMessage(assistantMessage.id, { content });
					},
					onError: () => {
						// The picture is already on screen; a failed acknowledgement
						// must not throw the turn away.
					}
				},
				assistantMessage.convId,
				abortController.signal
			);
		} catch {
			// same reason as onError above
		}
		return { result: agentResult, reflectContent: streamed };
	}

	/**
	 * THE LOOP: act, look, revise, until the model's own criteria are met.
	 *
	 * A turn used to be one render and a sentence about it. Now the model may
	 * open with an `agent-goal` block naming what "done" means, and every render
	 * is followed by a REFLECT turn that shows it the picture and asks for an
	 * `agent-check` verdict. `decideNextStep` owns every decision; this method
	 * only performs them.
	 *
	 * Two invariants, both load-bearing:
	 *   - The only request shown a `role:'tool'` message is the reflect turn,
	 *     and it keeps `tool_choice: 'none'` (see runImageTool). Without that
	 *     gemma-4-26B hallucinates a dalle block.
	 *   - Stop is checked at the top of every phase. Aborting the controller is
	 *     not enough on its own: getOrCreateAbortController hands the next
	 *     iteration a fresh one, so a loop would carry on past a Stop.
	 */
	private async runAgentLoop(
		priorMessages: (DatabaseMessage | ApiChatMessageData)[],
		assistantMessage: DatabaseMessage,
		firstToolCalls: string,
		firstContent: string
	): Promise<void> {
		const convId = assistantMessage.convId;
		const model = selectedModelName();
		const media: AgentMedia = {
			images: model ? (modelsStore.getModelModalities(model)?.vision ?? false) : false
		};

		let state: AgentRunState = initAgentState(
			parseAgentReport(firstContent).goal,
			firstToolCalls,
			{
				ceiling: Math.max(1, Number(config().agenticMaxTurns) || DEFAULT_AGENT_CEILING),
				// A clip cannot be looked at, and a text-only model cannot look:
				// either way the judge is blind and must not spin.
				blind: !media.images,
				// WHAT THIS TURN WAS OFFERED, so the act step can name a tool the
				// goal has not reached. "Call a tool now" reads as "draw another
				// one" to a model that has just drawn a picture.
				tools: ((this.getApiOptions().tools ?? []) as Array<{ function?: { name?: string } }>)
					.map((t) => t?.function?.name)
					.filter((name): name is string => typeof name === 'string' && name.length > 0)
			}
		);

		const alive = () =>
			!this.agentLoopCancelled.get(convId) &&
			!this.getOrCreateAbortController(convId).signal.aborted;

		// The visible half of the turn, kept so each reflect turn appends rather
		// than replaces.
		let visible = stripAgentBlocks(stripHermesToolCallLeak(firstContent));

		for (;;) {
			if (!alive()) {
				state = withStop(state, 'aborted');
				break;
			}
			const step = decideNextStep(state);
			if (step.kind === 'stop') {
				state = withStop(state, step.reason);
				break;
			}

			if (step.kind === 'execute') {
				// EVERY CALL THE TURN MADE. A storyboard request arrives as six
				// generate_image calls in one assistant turn; taking only the
				// first discarded five renders silently. Images first, and clips
				// only if there were no images, which keeps the existing rule
				// that one turn does not mix the two.
				const imageCalls = parseImageToolCalls(step.toolCalls);
				const videoCalls = imageCalls.length ? [] : parseVideoToolCalls(step.toolCalls);
				if (!imageCalls.length && !videoCalls.length) {
					state = withStop(state, 'unparseable');
					break;
				}

				let ran: { result: AgentToolResult; reflectContent: string } | null = null;
				for (const call of imageCalls) {
					if (!alive()) break;
					ran = await this.runImageTool(
						call,
						priorMessages,
						assistantMessage,
						step.toolCalls,
						visible,
						media,
						!state.goal && call === imageCalls[imageCalls.length - 1]
					);
					state = withToolResult(state, ran.result);
				}
				for (const call of videoCalls) {
					if (!alive()) break;
					ran = await this.runVideoTool(
						call,
						priorMessages,
						assistantMessage,
						step.toolCalls,
						visible
					);
					state = withToolResult(state, ran.result);
				}
				if (!ran) {
					state = withStop(state, alive() ? 'unparseable' : 'aborted');
					break;
				}
				// The batch is one thing to judge, however many pictures it drew.
				state = withBatch(state);
				// ONE PARSE FOR BOTH HALVES. The goal arrives HERE rather than on
				// the opening turn: with tools on the table gemma-4 returns
				// content "" beside its tool call, so the reflect turn is the
				// first place it can speak at all. The reflect turn happened
				// inside the tool method, so its verdict is recorded here and the
				// state machine never asks for a second one.
				const report = parseAgentReport(ran.reflectContent);
				if (!state.goal && report.goal) state = { ...state, goal: report.goal };
				state = withCheck(state, report.check);
				const spoken = stripAgentBlocks(stripHermesToolCallLeak(ran.reflectContent));
				if (spoken) {
					// ONE ATTEMPT, ONE PARAGRAPH BREAK IS NOT ENOUGH. A turn that
					// renders three times used to run all three verdicts together as
					// consecutive paragraphs, so the reader could not tell where the
					// model stopped talking about picture two. A rule marks the
					// boundary, and only appears once there is a boundary to mark.
					visible = visible ? `${visible}\n\n---\n\n${spoken}` : spoken;
				}
				await this.persistAgentState(assistantMessage.id, state);
				continue;
			}

			if (step.kind === 'reflect') {
				// Unreachable with the current tool methods, which reflect as part
				// of executing. Recorded rather than ignored so a future tool that
				// does not can be spotted.
				state = withCheck(state, null);
				continue;
			}

			// ACT: the model set a goal and then did not call anything, or a
			// revision is waiting. Ask again with one tool on the table.
			if (!alive()) {
				state = withStop(state, 'aborted');
				break;
			}
			const calls = await this.runActTurn(
				priorMessages,
				assistantMessage,
				step.toolName,
				step.instruction,
				visible
			);
			if (!calls) {
				state = withStop(state, 'unparseable');
				break;
			}
			state = withToolCalls(state, calls);
		}

		await this.persistAgentState(assistantMessage.id, state);
	}

	private async persistAgentState(messageId: string, state: AgentRunState): Promise<void> {
		const agent = serializeAgentState(state);
		await DatabaseService.updateMessage(messageId, { agent });
		conversationsStore.updateMessageAtIndex(conversationsStore.findMessageIndex(messageId), {
			agent
		});
	}

	/**
	 * Ask for one tool call, with only the tool the step named on the table.
	 *
	 * NO `tool_choice: 'required'`. Narrowing `tools` to one entry leaves the
	 * model nothing else to pick, and the instruction says what to do; forcing
	 * the grammar would also force a call on a turn where answering in words is
	 * the right move.
	 */
	private async runActTurn(
		priorMessages: (DatabaseMessage | ApiChatMessageData)[],
		assistantMessage: DatabaseMessage,
		toolName: string,
		instruction: string,
		visible: string
	): Promise<string | null> {
		const options = this.getApiOptions();
		if (toolName && Array.isArray(options.tools)) {
			const only = options.tools.filter((t) => t?.function?.name === toolName);
			if (only.length > 0) options.tools = only;
		}

		const messages: (DatabaseMessage | ApiChatMessageData)[] = [
			...priorMessages,
			{ role: 'user', content: instruction } as ApiChatMessageData
		];

		let toolCalls = '';
		try {
			await ChatService.sendMessage(
				messages,
				{
					...options,
					onToolCallChunk: (chunk: string) => {
						toolCalls = chunk;
					},
					onChunk: () => {
						// The act turn's prose is the model talking to itself about
						// what it is about to do; the user already has the picture
						// and the checklist.
					},
					onComplete: async () => {},
					onError: () => {}
				},
				assistantMessage.convId,
				this.getOrCreateAbortController(assistantMessage.convId).signal
			);
		} catch {
			return null;
		}
		void visible;
		return toolCalls || null;
	}

	/**
	 * The pictures THIS TURN drew, oldest first, labelled by the name the image
	 * tool gave them. What generate_video's keyframe list is resolved against.
	 */
	private renderedArtifacts(assistantMessage: DatabaseMessage): RenderedArtifact[] {
		const index = conversationsStore.findMessageIndex(assistantMessage.id);
		const extras =
			(conversationsStore.activeMessages[index]?.extra as DatabaseMessageExtra[] | undefined) ??
			(assistantMessage.extra as DatabaseMessageExtra[] | undefined) ??
			[];
		return extras
			.filter((e): e is DatabaseMessageExtraImageFile => e.type === AttachmentType.IMAGE)
			.map((e) => ({ label: e.name.replace(/\.png$/i, ''), dataUrl: e.base64Url }));
	}

	/**
	 * THE PICTURE THIS CONVERSATION ALREADY DREW, as base64 with no data: prefix.
	 *
	 * This is the join that makes chat -> image -> video one pipeline: without
	 * it "now animate that" renders a fresh scene that merely resembles what the
	 * user is looking at. The LAST one wins, searching backwards, because a long
	 * conversation may have drawn several and "that" means the most recent.
	 */
	private lastRenderedImageB64(
		messages: (DatabaseMessage | ApiChatMessageData)[]
	): string | null {
		for (let i = messages.length - 1; i >= 0; i--) {
			const extra = (messages[i] as DatabaseMessage).extra;
			if (!extra) continue;
			for (let j = extra.length - 1; j >= 0; j--) {
				const e = extra[j];
				if (e.type !== AttachmentType.IMAGE || !('base64Url' in e)) continue;
				const comma = e.base64Url.indexOf(',');
				return comma >= 0 ? e.base64Url.slice(comma + 1) : e.base64Url;
			}
		}
		return null;
	}

	/**
	 * ONE CLIP PER TURN, the image tool's shape exactly (see runImageTool): the
	 * mp4 is attached to the assistant message that asked for it, the
	 * assistant/tool pair is synthesised in memory for the acknowledgement turn,
	 * and `tool_choice: 'none'` on that turn is what bounds this at one render.
	 */
	private async runVideoTool(
		call: VideoToolCall,
		priorMessages: (DatabaseMessage | ApiChatMessageData)[],
		assistantMessage: DatabaseMessage,
		toolCallsJson: string,
		existingContent: string
	): Promise<{ result: AgentToolResult; reflectContent: string }> {
		const indexOf = () => conversationsStore.findMessageIndex(assistantMessage.id);

		this.toolRenderOwner = { convId: assistantMessage.convId, kind: 'video' };
		const result = await runVideoToolCall(call, {
			model: modelsStore.videoToolModel,
			lastImageB64: this.lastRenderedImageB64(priorMessages),
			// EVERY PICTURE THIS TURN DREW, so a keyframe named by label or by
			// position resolves to real bytes. Taken from the assistant message
			// being written, which is where the renders accumulate.
			rendered: this.renderedArtifacts(assistantMessage)
		});

		if (result.videoDataUrl) {
			const extra: DatabaseMessageExtra[] = [
				...((assistantMessage.extra ?? []) as DatabaseMessageExtra[]),
				{
					type: AttachmentType.VIDEO,
					name: `${call.prompt.slice(0, 60).replace(/[^\w .-]+/g, ' ').trim() || 'clip'}.mp4`,
					base64Url: result.videoDataUrl
				}
			];
			await DatabaseService.updateMessage(assistantMessage.id, { extra });
			conversationsStore.updateMessageAtIndex(indexOf(), { extra });
		}

		this.toolRenderOwner = null;

		const agentResult: AgentToolResult = {
			toolContent: result.toolContent,
			toolName: VIDEO_TOOL_NAME
		};

		const abortController = this.getOrCreateAbortController(assistantMessage.convId);
		if (abortController.signal.aborted) return { result: agentResult, reflectContent: '' };

		// A CLIP IS JUDGED BLIND. convertDbMessageToApiChatMessageData has no
		// VIDEO branch, so a rendered clip is invisible to any later turn; the
		// judge is told that rather than being handed nothing and left to guess.
		const followUp = buildReflectMessages(priorMessages, call, agentResult, toolCallsJson, {
			images: false
		});

		const options = this.getApiOptions();
		options.tool_choice = 'none';

		let streamed = '';
		const write = (text: string) => {
			const visible = stripAgentBlocks(stripHermesToolCallLeak(text));
			const content = existingContent ? `${existingContent}\n\n${visible}` : visible;
			this.setChatStreaming(assistantMessage.convId, content, assistantMessage.id);
			conversationsStore.updateMessageAtIndex(indexOf(), { content });
			return content;
		};

		try {
			await ChatService.sendMessage(
				followUp,
				{
					...options,
					onChunk: (chunk: string) => {
						streamed += chunk;
						write(streamed);
					},
					onComplete: async (finalContent?: string) => {
						streamed = finalContent || streamed;
						const content = write(streamed);
						await DatabaseService.updateMessage(assistantMessage.id, { content });
					},
					onError: () => {
						// The clip is already on screen; a failed acknowledgement
						// must not throw the turn away.
					}
				},
				assistantMessage.convId,
				abortController.signal
			);
		} catch {
			// same reason as onError above
		}
		return { result: agentResult, reflectContent: streamed };
	}

	private async streamChatCompletion(
		allMessages: (DatabaseMessage | ApiChatMessageData)[],
		assistantMessage: DatabaseMessage,
		onComplete?: (content: string) => Promise<void>,
		onError?: (error: Error) => void,
		modelOverride?: string | null
	): Promise<void> {
		// Ensure model props are cached before streaming (for correct n_ctx in processing info)
		if (isRouterMode()) {
			const modelName = modelOverride || selectedModelName();
			if (modelName && !modelsStore.getModelProps(modelName)) {
				await modelsStore.fetchModelProps(modelName);
			}
		}

		let streamedContent = '';
		let streamedReasoningContent = '';
		let streamedToolCallContent = '';
		let resolvedModel: string | null = null;
		let modelPersisted = false;

		const recordModel = (modelName: string | null | undefined, persistImmediately = true): void => {
			if (!modelName) return;
			const normalizedModel = normalizeModelName(modelName);
			if (!normalizedModel || normalizedModel === resolvedModel) return;
			resolvedModel = normalizedModel;
			const messageIndex = conversationsStore.findMessageIndex(assistantMessage.id);
			conversationsStore.updateMessageAtIndex(messageIndex, { model: normalizedModel });
			if (persistImmediately && !modelPersisted) {
				modelPersisted = true;
				DatabaseService.updateMessage(assistantMessage.id, { model: normalizedModel }).catch(() => {
					modelPersisted = false;
					resolvedModel = null;
				});
			}
		};

		this.startStreaming();
		this.setActiveProcessingConversation(assistantMessage.convId);

		const abortController = this.getOrCreateAbortController(assistantMessage.convId);

		// CONTEXT COMPACTION. Past the window the server stops the turn with
		// finish_reason: length (server-context.cpp:1417), and its ctx_shift
		// alternative cuts the raw token stream mid-message and is disabled
		// outright whenever an mmproj is loaded. Summarizing the oldest turns
		// here, on whole messages, is what keeps a long chat answerable.
		const compactionModel = modelOverride || selectedModelName();
		const nCtx =
			(compactionModel ? modelsStore.getModelContextSize(compactionModel) : null) ?? contextSize();
		let outgoingMessages = allMessages;
		if (nCtx && nCtx > 0) {
			const compacted = await compactForRequest(allMessages, {
				nCtx,
				model: compactionModel,
				signal: abortController.signal
			});
			outgoingMessages = compacted.messages as (DatabaseMessage | ApiChatMessageData)[];
			if (compacted.summary) {
				this.compactionNotices.set(assistantMessage.convId, {
					summarized: compacted.plan.summarize.length,
					kept: compacted.plan.keep.length,
					estimatedTokens: compacted.plan.estimatedTokens,
					budget: compacted.plan.budget
				});
			} else {
				this.compactionNotices.delete(assistantMessage.convId);
			}
		}

		const sendOptions = this.getApiOptions();
		// THE PROTOCOL RIDES WITH THE TOOLS. A host with no render tools never
		// sees it, and a conversation that already carries it is left alone.
		outgoingMessages = withAgentProtocol(
			outgoingMessages,
			Array.isArray(sendOptions.tools) && sendOptions.tools.length > 0
		) as (DatabaseMessage | ApiChatMessageData)[];

		await ChatService.sendMessage(
			outgoingMessages,
			{
				...sendOptions,
				...(modelOverride ? { model: modelOverride } : {}),
				onChunk: (chunk: string) => {
					streamedContent += chunk;
					this.setChatStreaming(assistantMessage.convId, streamedContent, assistantMessage.id);
					const idx = conversationsStore.findMessageIndex(assistantMessage.id);
					conversationsStore.updateMessageAtIndex(idx, { content: streamedContent });
				},
				onReasoningChunk: (reasoningChunk: string) => {
					streamedReasoningContent += reasoningChunk;
					const idx = conversationsStore.findMessageIndex(assistantMessage.id);
					conversationsStore.updateMessageAtIndex(idx, { thinking: streamedReasoningContent });
				},
				onToolCallChunk: (toolCallChunk: string) => {
					const chunk = toolCallChunk.trim();
					if (!chunk) return;
					streamedToolCallContent = chunk;
					const idx = conversationsStore.findMessageIndex(assistantMessage.id);
					conversationsStore.updateMessageAtIndex(idx, { toolCalls: streamedToolCallContent });
				},
				onModel: (modelName: string) => recordModel(modelName),
				onTimings: (timings?: ChatMessageTimings, promptProgress?: ChatMessagePromptProgress) => {
					const tokensPerSecond =
						timings?.predicted_ms && timings?.predicted_n
							? (timings.predicted_n / timings.predicted_ms) * 1000
							: 0;
					this.updateProcessingStateFromTimings(
						{
							prompt_n: timings?.prompt_n || 0,
							prompt_ms: timings?.prompt_ms,
							predicted_n: timings?.predicted_n || 0,
							predicted_per_second: tokensPerSecond,
							cache_n: timings?.cache_n || 0,
							prompt_progress: promptProgress
						},
						assistantMessage.convId
					);
				},
				onComplete: async (
					finalContent?: string,
					reasoningContent?: string,
					timings?: ChatMessageTimings,
					toolCallContent?: string
				) => {
					this.stopStreaming();

					const updateData: Record<string, unknown> = {
						content: finalContent || streamedContent,
						thinking: reasoningContent || streamedReasoningContent,
						toolCalls: toolCallContent || streamedToolCallContent,
						timings
					};
					if (resolvedModel && !modelPersisted) {
						updateData.model = resolvedModel;
					}
					await DatabaseService.updateMessage(assistantMessage.id, updateData);

					const idx = conversationsStore.findMessageIndex(assistantMessage.id);
					const uiUpdate: Partial<DatabaseMessage> = {
						content: updateData.content as string,
						toolCalls: updateData.toolCalls as string
					};
					if (timings) uiUpdate.timings = timings;
					if (resolvedModel) uiUpdate.model = resolvedModel;

					conversationsStore.updateMessageAtIndex(idx, uiUpdate);
					await conversationsStore.updateCurrentNode(assistantMessage.id);

					// THE TOOLS RUN HERE, INSIDE THE TURN, BEFORE LOADING IS
					// CLEARED. A render is seconds to minutes and the spinner
					// must stay on for all of it; clearing loading first would
					// make a working render look like a finished, empty answer.
					// Progress, previews and Cancel are the activity bar's,
					// unchanged.
					if (!abortController.signal.aborted) {
						await this.runAgentLoop(
							allMessages,
							assistantMessage,
							updateData.toolCalls as string,
							updateData.content as string
						);
					}

					if (onComplete) await onComplete(streamedContent);
					this.setChatLoading(assistantMessage.convId, false);
					this.clearChatStreaming(assistantMessage.convId);
					this.clearProcessingState(assistantMessage.convId);

					if (isRouterMode()) {
						modelsStore.fetchRouterModels().catch(console.error);
					}
				},
				onError: (error: Error) => {
					this.stopStreaming();

					if (this.isAbortError(error)) {
						this.setChatLoading(assistantMessage.convId, false);
						this.clearChatStreaming(assistantMessage.convId);
						this.clearProcessingState(assistantMessage.convId);

						return;
					}

					console.error('Streaming error:', error);

					this.setChatLoading(assistantMessage.convId, false);
					this.clearChatStreaming(assistantMessage.convId);
					this.clearProcessingState(assistantMessage.convId);

					const idx = conversationsStore.findMessageIndex(assistantMessage.id);

					if (idx !== -1) {
						const failedMessage = conversationsStore.removeMessageAtIndex(idx);
						if (failedMessage) DatabaseService.deleteMessage(failedMessage.id).catch(console.error);
					}

					const contextInfo = (
						error as Error & { contextInfo?: { n_prompt_tokens: number; n_ctx: number } }
					).contextInfo;

					this.showErrorDialog(
						error.name === 'TimeoutError' ? 'timeout' : 'server',
						error.message,
						contextInfo
					);

					if (onError) onError(error);
				}
			},
			assistantMessage.convId,
			abortController.signal
		);
	}

	/**
	 * Run a slash command against the active conversation.
	 *
	 * Compaction already happens on its own when a turn would not fit
	 * (streamChatCompletion). This is the same machinery on demand, for the
	 * times someone can see the conversation getting long and would rather pay
	 * for the summary now than have a turn pay for it later.
	 */
	private async runChatCommand(name: 'compact' | 'help', convId: string): Promise<void> {
		if (name === 'help') {
			this.commandNotices.set(convId, chatCommandHelp());
			return;
		}

		const model = selectedModelName();
		const nCtx = (model ? modelsStore.getModelContextSize(model) : null) ?? contextSize();
		if (!nCtx || nCtx <= 0) {
			this.commandNotices.set(convId, 'This host does not report a context size, so there is nothing to compact against.');
			return;
		}

		const messages = await DatabaseService.getConversationMessages(convId);
		const branch = filterByLeafNodeId(messages, conversationsStore.activeConversation?.currNode ?? '', true)
			.filter((m) => m.type !== 'root');
		if (branch.length === 0) {
			this.commandNotices.set(convId, 'Nothing to compact yet.');
			return;
		}

		this.setChatLoading(convId, true);
		try {
			// `headroom: 0` forces the plan rather than waiting for the window to
			// fill: the user asked for it now.
			const compacted = await compactForRequest(branch, {
				nCtx,
				model,
				headroom: 0.35
			});
			if (compacted.summary) {
				this.compactionNotices.set(convId, {
					summarized: compacted.plan.summarize.length,
					kept: compacted.plan.keep.length,
					estimatedTokens: compacted.plan.estimatedTokens,
					budget: compacted.plan.budget
				});
				this.commandNotices.set(
					convId,
					`Compacted ${compacted.plan.summarize.length} earlier messages. Your transcript is unchanged.`
				);
			} else {
				this.commandNotices.set(
					convId,
					compacted.plan.needed
						? 'The summary could not be produced, so nothing was compacted.'
						: 'This conversation already fits; nothing needed compacting.'
				);
			}
		} finally {
			this.setChatLoading(convId, false);
		}
	}

	async sendMessage(
		content: string,
		extras?: DatabaseMessageExtra[],
		onAccepted?: (conversationId: string) => void | Promise<void>
	): Promise<void> {
		if (!content.trim() && (!extras || extras.length === 0)) return;
		const activeConv = conversationsStore.activeConversation;
		if (activeConv && this.isChatLoading(activeConv.id)) return;

		// A COMMAND IS RUN, NOT SENT. Only when the message is nothing but the
		// command: "/compact this for me" is a sentence someone might mean.
		if (activeConv) {
			this.commandNotices.delete(activeConv.id);
			this.agentLoopCancelled.delete(activeConv.id);
		}
		const command = (!extras || extras.length === 0) && parseChatCommand(content);
		if (command && activeConv) {
			await this.runChatCommand(command.name, activeConv.id);
			return;
		}

		let isNewConversation = false;
		let ownerId = activeConv?.id;
		if (!activeConv) {
			ownerId = await conversationsStore.createConversation();
			isNewConversation = true;
		}
		const currentConv = conversationsStore.activeConversation;
		if (!currentConv || currentConv.id !== ownerId) return;
		const ownsConversation = () => conversationsStore.activeConversation?.id === ownerId;

		this.errorDialogState = null;
		this.setChatLoading(currentConv.id, true);
		this.clearChatStreaming(currentConv.id);

		try {
			if (isNewConversation) {
				const rootId = await DatabaseService.createRootMessage(currentConv.id);
				const currentConfig = config();
				const systemPrompt = currentConfig.systemMessage?.toString().trim();

				if (systemPrompt) {
					const systemMessage = await DatabaseService.createSystemMessage(
						currentConv.id,
						systemPrompt,
						rootId
					);

					if (ownsConversation()) conversationsStore.addMessageToActive(systemMessage);
				}
			}

			if (!ownsConversation()) {
				this.setChatLoading(currentConv.id, false);
				return;
			}
			const userMessage = await this.addMessage('user', content, 'text', '-1', extras, () =>
				onAccepted?.(currentConv.id)
			);
			if (!userMessage) throw new Error('Failed to add user message');
			if (!ownsConversation()) {
				this.setChatLoading(currentConv.id, false);
				return;
			}
			if (isNewConversation && content)
				await conversationsStore.updateConversationName(currentConv.id, content.trim());

			if (!ownsConversation()) {
				this.setChatLoading(currentConv.id, false);
				return;
			}
			const assistantMessage = await this.createAssistantMessage(userMessage.id);

			if (!assistantMessage) throw new Error('Failed to create assistant message');
			if (!ownsConversation()) {
				this.setChatLoading(currentConv.id, false);
				return;
			}

			conversationsStore.addMessageToActive(assistantMessage);
			await this.streamChatCompletion(
				conversationsStore.activeMessages.slice(0, -1),
				assistantMessage
			);
		} catch (error) {
			if (this.isAbortError(error)) {
				this.setChatLoading(currentConv.id, false);
				return;
			}
			console.error('Failed to send message:', error);
			this.setChatLoading(currentConv.id, false);
			if (!this.errorDialogState) {
				const dialogType =
					error instanceof Error && error.name === 'TimeoutError' ? 'timeout' : 'server';
				const contextInfo = (
					error as Error & { contextInfo?: { n_prompt_tokens: number; n_ctx: number } }
				).contextInfo;

				this.showErrorDialog(
					dialogType,
					error instanceof Error ? error.message : 'Unknown error',
					contextInfo
				);
			}
		}
	}

	async stopGeneration(): Promise<void> {
		const activeConv = conversationsStore.activeConversation;

		if (!activeConv) return;

		await this.stopGenerationForChat(activeConv.id);
	}

	async stopGenerationForChat(convId: string): Promise<void> {
		await this.savePartialResponseIfNeeded(convId);

		// Cancel the server-side render this chat started, if any. Scoped to the
		// owning conversation so Stop here never kills a render someone began on
		// the Images or Videos page.
		this.agentLoopCancelled.set(convId, true);

		if (this.toolRenderOwner?.convId === convId) {
			const { kind } = this.toolRenderOwner;
			this.toolRenderOwner = null;
			if (kind === 'image') imageStore.cancelGeneration();
			else videoStore.cancelGeneration();
		}

		this.stopStreaming();
		this.abortRequest(convId);
		this.setChatLoading(convId, false);
		this.clearChatStreaming(convId);
		this.clearProcessingState(convId);
	}

	/**
	 * Gets or creates an AbortController for a conversation
	 */
	private getOrCreateAbortController(convId: string): AbortController {
		let controller = this.abortControllers.get(convId);
		if (!controller || controller.signal.aborted) {
			controller = new AbortController();
			this.abortControllers.set(convId, controller);
		}
		return controller;
	}

	/**
	 * Aborts any ongoing request for a conversation
	 */
	private abortRequest(convId?: string): void {
		if (convId) {
			const controller = this.abortControllers.get(convId);
			if (controller) {
				controller.abort();
				this.abortControllers.delete(convId);
			}
		} else {
			for (const controller of this.abortControllers.values()) {
				controller.abort();
			}
			this.abortControllers.clear();
		}
	}

	private async savePartialResponseIfNeeded(convId?: string): Promise<void> {
		const conversationId = convId || conversationsStore.activeConversation?.id;

		if (!conversationId) return;

		const streamingState = this.chatStreamingStates.get(conversationId);

		if (!streamingState || !streamingState.response.trim()) return;

		const messages =
			conversationId === conversationsStore.activeConversation?.id
				? conversationsStore.activeMessages
				: await conversationsStore.getConversationMessages(conversationId);

		if (!messages.length) return;

		const lastMessage = messages[messages.length - 1];

		if (lastMessage?.role === 'assistant') {
			try {
				const updateData: { content: string; thinking?: string; timings?: ChatMessageTimings } = {
					content: streamingState.response
				};
				if (lastMessage.thinking?.trim()) updateData.thinking = lastMessage.thinking;
				const lastKnownState = this.getProcessingState(conversationId);
				if (lastKnownState) {
					updateData.timings = {
						prompt_n: lastKnownState.promptTokens || 0,
						prompt_ms: lastKnownState.promptMs,
						predicted_n: lastKnownState.tokensDecoded || 0,
						cache_n: lastKnownState.cacheTokens || 0,
						predicted_ms:
							lastKnownState.tokensPerSecond && lastKnownState.tokensDecoded
								? (lastKnownState.tokensDecoded / lastKnownState.tokensPerSecond) * 1000
								: undefined
					};
				}

				await DatabaseService.updateMessage(lastMessage.id, updateData);

				lastMessage.content = this.currentResponse;

				if (updateData.thinking) lastMessage.thinking = updateData.thinking;

				if (updateData.timings) lastMessage.timings = updateData.timings;
			} catch (error) {
				lastMessage.content = this.currentResponse;
				console.error('Failed to save partial response:', error);
			}
		}
	}

	async updateMessage(messageId: string, newContent: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) return;
		if (this.isLoading) this.stopGeneration();

		const result = this.getMessageByIdWithRole(messageId, 'user');
		if (!result) return;
		const { message: messageToUpdate, index: messageIndex } = result;
		const originalContent = messageToUpdate.content;

		try {
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const rootMessage = allMessages.find((m) => m.type === 'root' && m.parent === null);
			const isFirstUserMessage = rootMessage && messageToUpdate.parent === rootMessage.id;

			conversationsStore.updateMessageAtIndex(messageIndex, { content: newContent });
			await DatabaseService.updateMessage(messageId, { content: newContent });

			if (isFirstUserMessage && newContent.trim()) {
				await conversationsStore.updateConversationTitleWithConfirmation(
					activeConv.id,
					newContent.trim(),
					conversationsStore.titleUpdateConfirmationCallback
				);
			}

			const messagesToRemove = conversationsStore.activeMessages.slice(messageIndex + 1);

			for (const message of messagesToRemove) await DatabaseService.deleteMessage(message.id);

			conversationsStore.sliceActiveMessages(messageIndex + 1);
			conversationsStore.updateConversationTimestamp();

			this.setChatLoading(activeConv.id, true);
			this.clearChatStreaming(activeConv.id);

			const assistantMessage = await this.createAssistantMessage();

			if (!assistantMessage) throw new Error('Failed to create assistant message');

			conversationsStore.addMessageToActive(assistantMessage);

			await conversationsStore.updateCurrentNode(assistantMessage.id);
			await this.streamChatCompletion(
				conversationsStore.activeMessages.slice(0, -1),
				assistantMessage,
				undefined,
				() => {
					conversationsStore.updateMessageAtIndex(conversationsStore.findMessageIndex(messageId), {
						content: originalContent
					});
				}
			);
		} catch (error) {
			if (!this.isAbortError(error)) console.error('Failed to update message:', error);
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Regeneration
	// ─────────────────────────────────────────────────────────────────────────────

	async regenerateMessage(messageId: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv || this.isLoading) return;

		const result = this.getMessageByIdWithRole(messageId, 'assistant');
		if (!result) return;
		const { index: messageIndex } = result;

		try {
			const messagesToRemove = conversationsStore.activeMessages.slice(messageIndex);
			for (const message of messagesToRemove) await DatabaseService.deleteMessage(message.id);
			conversationsStore.sliceActiveMessages(messageIndex);
			conversationsStore.updateConversationTimestamp();

			this.setChatLoading(activeConv.id, true);
			this.clearChatStreaming(activeConv.id);

			const parentMessageId =
				conversationsStore.activeMessages.length > 0
					? conversationsStore.activeMessages[conversationsStore.activeMessages.length - 1].id
					: undefined;
			const assistantMessage = await this.createAssistantMessage(parentMessageId);
			if (!assistantMessage) throw new Error('Failed to create assistant message');
			conversationsStore.addMessageToActive(assistantMessage);
			await this.streamChatCompletion(
				conversationsStore.activeMessages.slice(0, -1),
				assistantMessage
			);
		} catch (error) {
			if (!this.isAbortError(error)) console.error('Failed to regenerate message:', error);
			this.setChatLoading(activeConv?.id || '', false);
		}
	}

	async getDeletionInfo(messageId: string): Promise<{
		totalCount: number;
		userMessages: number;
		assistantMessages: number;
		messageTypes: string[];
	}> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv)
			return { totalCount: 0, userMessages: 0, assistantMessages: 0, messageTypes: [] };
		const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
		const messageToDelete = allMessages.find((m) => m.id === messageId);

		// For system messages, don't count descendants as they will be preserved (reparented to root)
		if (messageToDelete?.role === 'system') {
			const messagesToDelete = allMessages.filter((m) => m.id === messageId);
			let userMessages = 0,
				assistantMessages = 0;
			const messageTypes: string[] = [];

			for (const msg of messagesToDelete) {
				if (msg.role === 'user') {
					userMessages++;
					if (!messageTypes.includes('user message')) messageTypes.push('user message');
				} else if (msg.role === 'assistant') {
					assistantMessages++;
					if (!messageTypes.includes('assistant response')) messageTypes.push('assistant response');
				}
			}

			return { totalCount: 1, userMessages, assistantMessages, messageTypes };
		}

		const descendants = findDescendantMessages(allMessages, messageId);
		const allToDelete = [messageId, ...descendants];
		const messagesToDelete = allMessages.filter((m) => allToDelete.includes(m.id));
		let userMessages = 0,
			assistantMessages = 0;
		const messageTypes: string[] = [];
		for (const msg of messagesToDelete) {
			if (msg.role === 'user') {
				userMessages++;
				if (!messageTypes.includes('user message')) messageTypes.push('user message');
			} else if (msg.role === 'assistant') {
				assistantMessages++;
				if (!messageTypes.includes('assistant response')) messageTypes.push('assistant response');
			}
		}
		return { totalCount: allToDelete.length, userMessages, assistantMessages, messageTypes };
	}

	async deleteMessage(messageId: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) return;
		try {
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const messageToDelete = allMessages.find((m) => m.id === messageId);
			if (!messageToDelete) return;

			const currentPath = filterByLeafNodeId(allMessages, activeConv.currNode || '', false);
			const isInCurrentPath = currentPath.some((m) => m.id === messageId);

			if (isInCurrentPath && messageToDelete.parent) {
				const siblings = allMessages.filter(
					(m) => m.parent === messageToDelete.parent && m.id !== messageId
				);

				if (siblings.length > 0) {
					const latestSibling = siblings.reduce((latest, sibling) =>
						sibling.timestamp > latest.timestamp ? sibling : latest
					);
					await conversationsStore.updateCurrentNode(findLeafNode(allMessages, latestSibling.id));
				} else if (messageToDelete.parent) {
					await conversationsStore.updateCurrentNode(
						findLeafNode(allMessages, messageToDelete.parent)
					);
				}
			}
			await DatabaseService.deleteMessageCascading(activeConv.id, messageId);
			await conversationsStore.refreshActiveMessages();

			conversationsStore.updateConversationTimestamp();
		} catch (error) {
			console.error('Failed to delete message:', error);
		}
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Editing
	// ─────────────────────────────────────────────────────────────────────────────

	clearEditMode(): void {
		this.isEditModeActive = false;
		this.addFilesHandler = null;
	}

	async continueAssistantMessage(messageId: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv || this.isLoading) return;

		const result = this.getMessageByIdWithRole(messageId, 'assistant');
		if (!result) return;
		const { message: msg, index: idx } = result;

		if (this.isChatLoading(activeConv.id)) return;

		try {
			this.errorDialogState = null;
			this.setChatLoading(activeConv.id, true);
			this.clearChatStreaming(activeConv.id);

			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const dbMessage = allMessages.find((m) => m.id === messageId);

			if (!dbMessage) {
				this.setChatLoading(activeConv.id, false);

				return;
			}

			const originalContent = dbMessage.content;
			const originalThinking = dbMessage.thinking || '';

			const conversationContext = conversationsStore.activeMessages.slice(0, idx);
			const contextWithContinue = [
				...conversationContext,
				{ role: 'assistant' as const, content: originalContent }
			];

			let appendedContent = '',
				appendedThinking = '',
				hasReceivedContent = false;

			const abortController = this.getOrCreateAbortController(msg.convId);

			await ChatService.sendMessage(
				contextWithContinue,
				{
					...this.getApiOptions(),

					onChunk: (chunk: string) => {
						hasReceivedContent = true;
						appendedContent += chunk;
						const fullContent = originalContent + appendedContent;
						this.setChatStreaming(msg.convId, fullContent, msg.id);
						conversationsStore.updateMessageAtIndex(idx, { content: fullContent });
					},

					onReasoningChunk: (reasoningChunk: string) => {
						hasReceivedContent = true;
						appendedThinking += reasoningChunk;
						conversationsStore.updateMessageAtIndex(idx, {
							thinking: originalThinking + appendedThinking
						});
					},

					onTimings: (timings?: ChatMessageTimings, promptProgress?: ChatMessagePromptProgress) => {
						const tokensPerSecond =
							timings?.predicted_ms && timings?.predicted_n
								? (timings.predicted_n / timings.predicted_ms) * 1000
								: 0;
						this.updateProcessingStateFromTimings(
							{
								prompt_n: timings?.prompt_n || 0,
								prompt_ms: timings?.prompt_ms,
								predicted_n: timings?.predicted_n || 0,
								predicted_per_second: tokensPerSecond,
								cache_n: timings?.cache_n || 0,
								prompt_progress: promptProgress
							},
							msg.convId
						);
					},

					onComplete: async (
						finalContent?: string,
						reasoningContent?: string,
						timings?: ChatMessageTimings
					) => {
						const fullContent = originalContent + (finalContent || appendedContent);
						const fullThinking = originalThinking + (reasoningContent || appendedThinking);
						await DatabaseService.updateMessage(msg.id, {
							content: fullContent,
							thinking: fullThinking,
							timestamp: Date.now(),
							timings
						});
						conversationsStore.updateMessageAtIndex(idx, {
							content: fullContent,
							thinking: fullThinking,
							timestamp: Date.now(),
							timings
						});
						conversationsStore.updateConversationTimestamp();
						this.setChatLoading(msg.convId, false);
						this.clearChatStreaming(msg.convId);
						this.clearProcessingState(msg.convId);
					},

					onError: async (error: Error) => {
						if (this.isAbortError(error)) {
							if (hasReceivedContent && appendedContent) {
								await DatabaseService.updateMessage(msg.id, {
									content: originalContent + appendedContent,
									thinking: originalThinking + appendedThinking,
									timestamp: Date.now()
								});
								conversationsStore.updateMessageAtIndex(idx, {
									content: originalContent + appendedContent,
									thinking: originalThinking + appendedThinking,
									timestamp: Date.now()
								});
							}
							this.setChatLoading(msg.convId, false);
							this.clearChatStreaming(msg.convId);
							this.clearProcessingState(msg.convId);
							return;
						}
						console.error('Continue generation error:', error);
						conversationsStore.updateMessageAtIndex(idx, {
							content: originalContent,
							thinking: originalThinking
						});
						await DatabaseService.updateMessage(msg.id, {
							content: originalContent,
							thinking: originalThinking
						});
						this.setChatLoading(msg.convId, false);
						this.clearChatStreaming(msg.convId);
						this.clearProcessingState(msg.convId);
						this.showErrorDialog(
							error.name === 'TimeoutError' ? 'timeout' : 'server',
							error.message
						);
					}
				},
				msg.convId,
				abortController.signal
			);
		} catch (error) {
			if (!this.isAbortError(error)) console.error('Failed to continue message:', error);
			if (activeConv) this.setChatLoading(activeConv.id, false);
		}
	}

	async editAssistantMessage(
		messageId: string,
		newContent: string,
		shouldBranch: boolean
	): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv || this.isLoading) return;

		const result = this.getMessageByIdWithRole(messageId, 'assistant');
		if (!result) return;
		const { message: msg, index: idx } = result;

		try {
			if (shouldBranch) {
				const newMessage = await DatabaseService.createMessageBranch(
					{
						convId: msg.convId,
						type: msg.type,
						timestamp: Date.now(),
						role: msg.role,
						content: newContent,
						thinking: msg.thinking || '',
						toolCalls: msg.toolCalls || '',
						children: [],
						model: msg.model
					},
					msg.parent!
				);
				await conversationsStore.updateCurrentNode(newMessage.id);
			} else {
				await DatabaseService.updateMessage(msg.id, { content: newContent });
				await conversationsStore.updateCurrentNode(msg.id);
				conversationsStore.updateMessageAtIndex(idx, {
					content: newContent
				});
			}
			conversationsStore.updateConversationTimestamp();
			await conversationsStore.refreshActiveMessages();
		} catch (error) {
			console.error('Failed to edit assistant message:', error);
		}
	}

	async editUserMessagePreserveResponses(
		messageId: string,
		newContent: string,
		newExtras?: DatabaseMessageExtra[]
	): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv) return;

		const result = this.getMessageByIdWithRole(messageId, 'user');
		if (!result) return;
		const { message: msg, index: idx } = result;

		try {
			const updateData: Partial<DatabaseMessage> = {
				content: newContent
			};

			// Update extras if provided (including empty array to clear attachments)
			// Deep clone to avoid Proxy objects from Svelte reactivity
			if (newExtras !== undefined) {
				updateData.extra = JSON.parse(JSON.stringify(newExtras));
			}

			await DatabaseService.updateMessage(messageId, updateData);
			conversationsStore.updateMessageAtIndex(idx, updateData);

			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const rootMessage = allMessages.find((m) => m.type === 'root' && m.parent === null);

			if (rootMessage && msg.parent === rootMessage.id && newContent.trim()) {
				await conversationsStore.updateConversationTitleWithConfirmation(
					activeConv.id,
					newContent.trim(),
					conversationsStore.titleUpdateConfirmationCallback
				);
			}
			conversationsStore.updateConversationTimestamp();
		} catch (error) {
			console.error('Failed to edit user message:', error);
		}
	}

	async editMessageWithBranching(
		messageId: string,
		newContent: string,
		newExtras?: DatabaseMessageExtra[]
	): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv || this.isLoading) return;

		let result = this.getMessageByIdWithRole(messageId, 'user');

		if (!result) {
			result = this.getMessageByIdWithRole(messageId, 'system');
		}

		if (!result) return;
		const { message: msg } = result;

		try {
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const rootMessage = allMessages.find((m) => m.type === 'root' && m.parent === null);
			const isFirstUserMessage =
				msg.role === 'user' && rootMessage && msg.parent === rootMessage.id;

			const parentId = msg.parent || rootMessage?.id;
			if (!parentId) return;

			// Use newExtras if provided, otherwise copy existing extras
			// Deep clone to avoid Proxy objects from Svelte reactivity
			const extrasToUse =
				newExtras !== undefined
					? JSON.parse(JSON.stringify(newExtras))
					: msg.extra
						? JSON.parse(JSON.stringify(msg.extra))
						: undefined;

			const newMessage = await DatabaseService.createMessageBranch(
				{
					convId: msg.convId,
					type: msg.type,
					timestamp: Date.now(),
					role: msg.role,
					content: newContent,
					thinking: msg.thinking || '',
					toolCalls: msg.toolCalls || '',
					children: [],
					extra: extrasToUse,
					model: msg.model
				},
				parentId
			);
			await conversationsStore.updateCurrentNode(newMessage.id);
			conversationsStore.updateConversationTimestamp();

			if (isFirstUserMessage && newContent.trim()) {
				await conversationsStore.updateConversationTitleWithConfirmation(
					activeConv.id,
					newContent.trim(),
					conversationsStore.titleUpdateConfirmationCallback
				);
			}
			await conversationsStore.refreshActiveMessages();

			if (msg.role === 'user') {
				await this.generateResponseForMessage(newMessage.id);
			}
		} catch (error) {
			console.error('Failed to edit message with branching:', error);
		}
	}

	async regenerateMessageWithBranching(messageId: string, modelOverride?: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;
		if (!activeConv || this.isLoading) return;
		try {
			const idx = conversationsStore.findMessageIndex(messageId);
			if (idx === -1) return;
			const msg = conversationsStore.activeMessages[idx];
			if (msg.role !== 'assistant') return;

			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const parentMessage = allMessages.find((m) => m.id === msg.parent);
			if (!parentMessage) return;

			this.setChatLoading(activeConv.id, true);
			this.clearChatStreaming(activeConv.id);

			const newAssistantMessage = await DatabaseService.createMessageBranch(
				{
					convId: activeConv.id,
					type: 'text',
					timestamp: Date.now(),
					role: 'assistant',
					content: '',
					thinking: '',
					toolCalls: '',
					children: [],
					model: null
				},
				parentMessage.id
			);
			await conversationsStore.updateCurrentNode(newAssistantMessage.id);
			conversationsStore.updateConversationTimestamp();
			await conversationsStore.refreshActiveMessages();

			const conversationPath = filterByLeafNodeId(
				allMessages,
				parentMessage.id,
				false
			) as DatabaseMessage[];
			// Use modelOverride if provided, otherwise use the original message's model
			// If neither is available, don't pass model (will use global selection)
			const modelToUse = modelOverride || msg.model || undefined;
			await this.streamChatCompletion(
				conversationPath,
				newAssistantMessage,
				undefined,
				undefined,
				modelToUse
			);
		} catch (error) {
			if (!this.isAbortError(error))
				console.error('Failed to regenerate message with branching:', error);
			this.setChatLoading(activeConv?.id || '', false);
		}
	}

	private async generateResponseForMessage(userMessageId: string): Promise<void> {
		const activeConv = conversationsStore.activeConversation;

		if (!activeConv) return;

		this.errorDialogState = null;
		this.setChatLoading(activeConv.id, true);
		this.clearChatStreaming(activeConv.id);

		try {
			const allMessages = await conversationsStore.getConversationMessages(activeConv.id);
			const conversationPath = filterByLeafNodeId(
				allMessages,
				userMessageId,
				false
			) as DatabaseMessage[];
			const assistantMessage = await DatabaseService.createMessageBranch(
				{
					convId: activeConv.id,
					type: 'text',
					timestamp: Date.now(),
					role: 'assistant',
					content: '',
					thinking: '',
					toolCalls: '',
					children: [],
					model: null
				},
				userMessageId
			);
			conversationsStore.addMessageToActive(assistantMessage);
			await this.streamChatCompletion(conversationPath, assistantMessage);
		} catch (error) {
			console.error('Failed to generate response:', error);
			this.setChatLoading(activeConv.id, false);
		}
	}

	getAddFilesHandler(): ((files: File[]) => void) | null {
		return this.addFilesHandler;
	}

	savePendingDraft(message: string, files: ChatUploadedFile[]): void {
		this._pendingDraftMessage = message;
		this._pendingDraftFiles = [...files];
	}

	consumePendingDraft(): { message: string; files: ChatUploadedFile[] } | null {
		if (!this._pendingDraftMessage && this._pendingDraftFiles.length === 0) {
			return null;
		}

		const draft = {
			message: this._pendingDraftMessage,
			files: [...this._pendingDraftFiles]
		};

		this._pendingDraftMessage = '';
		this._pendingDraftFiles = [];

		return draft;
	}

	hasPendingDraft(): boolean {
		return Boolean(this._pendingDraftMessage) || this._pendingDraftFiles.length > 0;
	}

	public getAllLoadingChats(): string[] {
		return Array.from(this.chatLoadingStates.keys());
	}

	public getAllStreamingChats(): string[] {
		return Array.from(this.chatStreamingStates.keys());
	}

	public getChatStreamingPublic(
		convId: string
	): { response: string; messageId: string } | undefined {
		return this.getChatStreaming(convId);
	}

	public isChatLoadingPublic(convId: string): boolean {
		return this.isChatLoading(convId);
	}

	isEditing(): boolean {
		return this.isEditModeActive;
	}

	setEditModeActive(handler: (files: File[]) => void): void {
		this.isEditModeActive = true;
		this.addFilesHandler = handler;
	}

	// ─────────────────────────────────────────────────────────────────────────────
	// Utilities
	// ─────────────────────────────────────────────────────────────────────────────

	private getApiOptions(): Record<string, unknown> {
		const currentConfig = config();
		const hasValue = (value: unknown): boolean =>
			value !== undefined && value !== null && value !== '';

		const apiOptions: Record<string, unknown> = { stream: true, timings_per_token: true };

		// Model selection (required in ROUTER mode)
		if (isRouterMode()) {
			const modelName = selectedModelName();
			if (modelName) apiOptions.model = modelName;
		}

		// Config options needed by ChatService
		if (currentConfig.systemMessage) apiOptions.systemMessage = currentConfig.systemMessage;
		if (currentConfig.disableReasoningParsing) apiOptions.disableReasoningParsing = true;

		if (hasValue(currentConfig.temperature))
			apiOptions.temperature = Number(currentConfig.temperature);
		if (hasValue(currentConfig.max_tokens))
			apiOptions.max_tokens = Number(currentConfig.max_tokens);
		if (hasValue(currentConfig.dynatemp_range))
			apiOptions.dynatemp_range = Number(currentConfig.dynatemp_range);
		if (hasValue(currentConfig.dynatemp_exponent))
			apiOptions.dynatemp_exponent = Number(currentConfig.dynatemp_exponent);
		if (hasValue(currentConfig.top_k)) apiOptions.top_k = Number(currentConfig.top_k);
		if (hasValue(currentConfig.top_p)) apiOptions.top_p = Number(currentConfig.top_p);
		if (hasValue(currentConfig.min_p)) apiOptions.min_p = Number(currentConfig.min_p);
		if (hasValue(currentConfig.xtc_probability))
			apiOptions.xtc_probability = Number(currentConfig.xtc_probability);
		if (hasValue(currentConfig.xtc_threshold))
			apiOptions.xtc_threshold = Number(currentConfig.xtc_threshold);
		if (hasValue(currentConfig.typ_p)) apiOptions.typ_p = Number(currentConfig.typ_p);
		if (hasValue(currentConfig.repeat_last_n))
			apiOptions.repeat_last_n = Number(currentConfig.repeat_last_n);
		if (hasValue(currentConfig.repeat_penalty))
			apiOptions.repeat_penalty = Number(currentConfig.repeat_penalty);
		if (hasValue(currentConfig.presence_penalty))
			apiOptions.presence_penalty = Number(currentConfig.presence_penalty);
		if (hasValue(currentConfig.frequency_penalty))
			apiOptions.frequency_penalty = Number(currentConfig.frequency_penalty);
		if (hasValue(currentConfig.dry_multiplier))
			apiOptions.dry_multiplier = Number(currentConfig.dry_multiplier);
		if (hasValue(currentConfig.dry_base)) apiOptions.dry_base = Number(currentConfig.dry_base);
		if (hasValue(currentConfig.dry_allowed_length))
			apiOptions.dry_allowed_length = Number(currentConfig.dry_allowed_length);
		if (hasValue(currentConfig.dry_penalty_last_n))
			apiOptions.dry_penalty_last_n = Number(currentConfig.dry_penalty_last_n);
		if (currentConfig.samplers) apiOptions.samplers = currentConfig.samplers;
		if (currentConfig.backend_sampling)
			apiOptions.backend_sampling = currentConfig.backend_sampling;
		if (currentConfig.custom) apiOptions.custom = currentConfig.custom;

		// THE IMAGE TOOL IS OFFERED ONLY WHEN THE HOST CAN RUN IT.
		// `imageToolModel` is the router's own setting (GET /v1/settings). With
		// no image model configured the tool is not mentioned at all, so the
		// model can never promise a picture this host cannot render.
		//
		// AND THE VIDEO TOOL, on the same rule and from the same document
		// (`video_model`). They are independent: a host can hold a diffusion
		// checkpoint and no LTX bundle, and offering a tool that host cannot run
		// is how a model comes to promise a clip that never arrives.
		const tools = [];
		if (modelsStore.imageToolModel) tools.push(buildImageTool());
		if (modelsStore.videoToolModel) tools.push(buildVideoTool());
		if (tools.length) apiOptions.tools = tools;

		return apiOptions;
	}
}

export const chatStore = new ChatStore();

export const activeProcessingState = () => chatStore.activeProcessingState;
export const clearEditMode = () => chatStore.clearEditMode();
export const currentResponse = () => chatStore.currentResponse;
export const errorDialog = () => chatStore.errorDialogState;
export const getAddFilesHandler = () => chatStore.getAddFilesHandler();
export const getAllLoadingChats = () => chatStore.getAllLoadingChats();
export const getAllStreamingChats = () => chatStore.getAllStreamingChats();
export const getChatStreaming = (convId: string) => chatStore.getChatStreamingPublic(convId);
export const isChatLoading = (convId: string) => chatStore.isChatLoadingPublic(convId);
export const isChatStreaming = () => chatStore.isStreaming();
export const isEditing = () => chatStore.isEditing();
export const isLoading = () => chatStore.isLoading;
export const setEditModeActive = (handler: (files: File[]) => void) =>
	chatStore.setEditModeActive(handler);
export const pendingEditMessageId = () => chatStore.pendingEditMessageId;
export const clearPendingEditMessageId = () => (chatStore.pendingEditMessageId = null);
export const removeSystemPromptPlaceholder = (messageId: string) =>
	chatStore.removeSystemPromptPlaceholder(messageId);
export const compactionNotice = (convId: string) => chatStore.compactionNotices.get(convId) ?? null;
export const commandNotice = (convId: string) => chatStore.commandNotices.get(convId) ?? null;
