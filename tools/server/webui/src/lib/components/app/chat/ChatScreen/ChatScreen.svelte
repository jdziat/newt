<script lang="ts">
	import { afterNavigate } from '$app/navigation';
	import {
		ChatForm,
		ChatScreenHeader,
		ChatMessages,
		ChatScreenProcessingInfo,
		DialogEmptyFileAlert,
		DialogChatError,
		ServerLoadingSplash,
		DialogConfirmation
	} from '$lib/components/app';
	import * as Alert from '$lib/components/ui/alert';
	import * as AlertDialog from '$lib/components/ui/alert-dialog';
	import {
		AUTO_SCROLL_AT_BOTTOM_THRESHOLD,
		AUTO_SCROLL_INTERVAL,
		INITIAL_SCROLL_DELAY,
		PIN_SETTLE_MS
	} from '$lib/constants/auto-scroll';
	import {
		chatStore,
		errorDialog,
		isLoading,
		isChatStreaming,
		isEditing,
		getAddFilesHandler,
		compactionNotice,
		commandNotice
	} from '$lib/stores/chat.svelte';
	import {
		conversationsStore,
		activeMessages,
		activeConversation
	} from '$lib/stores/conversations.svelte';
	import { config } from '$lib/stores/settings.svelte';
	import { serverLoading, serverError, serverStore, isRouterMode } from '$lib/stores/server.svelte';
	import { modelsStore, modelOptions, selectedModelId } from '$lib/stores/models.svelte';
	import { isFileTypeSupported, filterFilesByModalities } from '$lib/utils';
	import { parseFilesToMessageExtras, processFilesToChatUploaded } from '$lib/utils/browser-only';
	import { onMount, onDestroy, untrack } from 'svelte';
	import { getChatDraft, moveNewChatDraft } from '$lib/services/chat-draft.svelte';
	import { fade, fly, slide } from 'svelte/transition';
	import { Trash2, AlertTriangle, RefreshCw } from '@lucide/svelte';
	import ChatScreenDragOverlay from './ChatScreenDragOverlay.svelte';
	import ChatConfigSidebar from '../ChatConfigSidebar/ChatConfigSidebar.svelte';

	let { showCenteredEmpty = false, draftKey = 'new-chat' } = $props<{
		showCenteredEmpty?: boolean;
		draftKey?: string;
	}>();
	let screenAlive = true;
	onDestroy(() => {
		screenAlive = false;
		// The pin holds a ResizeObserver and a timer; leaving either alive after
		// the screen goes would scroll a container that no longer exists.
		releasePin();
	});

	let disableAutoScroll = $derived(Boolean(config().disableAutoScroll));
	let autoScrollEnabled = $state(true);
	let chatScrollContainer: HTMLDivElement | undefined = $state();
	let dragCounter = $state(0);
	let isDragOver = $state(false);
	let lastScrollTop = $state(0);
	let scrollInterval: ReturnType<typeof setInterval> | undefined;
	let scrollTimeout: ReturnType<typeof setTimeout> | undefined;
	let showFileErrorDialog = $state(false);
	let uploadedFiles = $state<ChatUploadedFile[]>([]);
	let userScrolledUp = $state(false);

	let fileErrorData = $state<{
		generallyUnsupported: File[];
		modalityUnsupported: File[];
		modalityReasons: Record<string, string>;
		supportedTypes: string[];
	}>({
		generallyUnsupported: [],
		modalityUnsupported: [],
		modalityReasons: {},
		supportedTypes: []
	});

	let showDeleteDialog = $state(false);

	let showEmptyFileDialog = $state(false);

	let emptyFileNames = $state<string[]>([]);

	let initialMessage = $state('');

	let isEmpty = $derived(
		showCenteredEmpty && !activeConversation() && activeMessages().length === 0 && !isLoading()
	);

	let activeErrorDialog = $derived(errorDialog());
	let isServerLoading = $derived(serverLoading());
	let hasPropsError = $derived(!!serverError());

	let isCurrentConversationLoading = $derived(isLoading() || isChatStreaming());

	// What the last request had to summarize away to fit the window. The stored
	// transcript is untouched; this says what the MODEL was shown.
	let compaction = $derived(activeConversation()?.id ? compactionNotice(activeConversation()!.id) : null);

	// What a slash command had to say. Cleared the next time a message is sent.
	let command = $derived(activeConversation()?.id ? commandNotice(activeConversation()!.id) : null);

	let isRouter = $derived(isRouterMode());

	// What this host can actually do, from the same settings the tools are gated
	// on, so the welcome never promises a capability that is switched off.
	let canDraw = $derived(!!modelsStore.imageToolModel);
	let canFilm = $derived(!!modelsStore.videoToolModel);

	// STARTERS THAT DEMONSTRATE THE LOOP, not generic chat openers. Only offered
	// for a capability the host has a model for, so a chip never asks for a
	// render the server would refuse. Clicking one fills the composer rather
	// than sending: the point is that the prompt is editable.
	let starters = $derived([
		...(canDraw
			? [
					'A lone red fox on a wind-scoured ridge at sunrise, 85mm, shallow depth of field',
					'A poster for a jazz night: deep blue, one brass horn, heavy grain'
				]
			: []),
		...(canFilm ? ['A five second clip: rain on a neon street, slow dolly forward'] : [])
	]);

	let conversationModel = $derived(
		chatStore.getConversationModel(activeMessages() as DatabaseMessage[])
	);

	let activeModelId = $derived.by(() => {
		const options = modelOptions();

		if (!isRouter) {
			return options.length > 0 ? options[0].model : null;
		}

		const selectedId = selectedModelId();
		if (selectedId) {
			const model = options.find((m) => m.id === selectedId);
			if (model) return model.model;
		}

		if (conversationModel) {
			const model = options.find((m) => m.model === conversationModel);
			if (model) return model.model;
		}

		return null;
	});

	let modelPropsVersion = $state(0);

	$effect(() => {
		if (activeModelId) {
			const cached = modelsStore.getModelProps(activeModelId);
			if (!cached) {
				modelsStore.fetchModelProps(activeModelId).then(() => {
					modelPropsVersion++;
				});
			}
		}
	});

	let hasAudioModality = $derived.by(() => {
		if (activeModelId) {
			void modelPropsVersion;
			return modelsStore.modelSupportsAudio(activeModelId);
		}

		return false;
	});

	let hasVisionModality = $derived.by(() => {
		if (activeModelId) {
			void modelPropsVersion;

			return modelsStore.modelSupportsVision(activeModelId);
		}

		return false;
	});

	async function handleDeleteConfirm() {
		const conversation = activeConversation();

		if (conversation) {
			await conversationsStore.deleteConversation(conversation.id);
		}

		showDeleteDialog = false;
	}

	function handleDragEnter(event: DragEvent) {
		event.preventDefault();

		dragCounter++;

		if (event.dataTransfer?.types.includes('Files')) {
			isDragOver = true;
		}
	}

	function handleDragLeave(event: DragEvent) {
		event.preventDefault();

		dragCounter--;

		if (dragCounter === 0) {
			isDragOver = false;
		}
	}

	function handleErrorDialogOpenChange(open: boolean) {
		if (!open) {
			chatStore.dismissErrorDialog();
		}
	}

	function handleDragOver(event: DragEvent) {
		event.preventDefault();
	}

	function handleDrop(event: DragEvent) {
		event.preventDefault();

		isDragOver = false;
		dragCounter = 0;

		if (event.dataTransfer?.files) {
			const files = Array.from(event.dataTransfer.files);

			if (isEditing()) {
				const handler = getAddFilesHandler();

				if (handler) {
					handler(files);
					return;
				}
			}

			processFiles(files);
		}
	}

	function handleFileRemove(fileId: string) {
		uploadedFiles = uploadedFiles.filter((f) => f.id !== fileId);
	}

	function handleFileUpload(files: File[]) {
		processFiles(files);
	}

	function handleKeydown(event: KeyboardEvent) {
		const isCtrlOrCmd = event.ctrlKey || event.metaKey;

		if (isCtrlOrCmd && event.shiftKey && (event.key === 'd' || event.key === 'D')) {
			event.preventDefault();
			if (activeConversation()) {
				showDeleteDialog = true;
			}
		}
	}

	async function handleSystemPromptAdd(draft: { message: string; files: ChatUploadedFile[] }) {
		if (draft.message || draft.files.length > 0) {
			chatStore.savePendingDraft(draft.message, draft.files);
		}

		const ownerDraft = getChatDraft(draftKey);
		await ownerDraft.loaded;
		await ownerDraft.update(draft);
		await chatStore.addSystemPrompt();
		const destinationId = activeConversation()?.id;
		if (draftKey === 'new-chat' && destinationId) await moveNewChatDraft(destinationId);
	}

	function handleScroll() {
		if (disableAutoScroll || !chatScrollContainer) return;

		const { scrollTop, scrollHeight, clientHeight } = chatScrollContainer;
		const distanceFromBottom = scrollHeight - scrollTop - clientHeight;
		const isAtBottom = distanceFromBottom < AUTO_SCROLL_AT_BOTTOM_THRESHOLD;

		if (scrollTop < lastScrollTop && !isAtBottom) {
			userScrolledUp = true;
			autoScrollEnabled = false;
		} else if (isAtBottom && userScrolledUp) {
			userScrolledUp = false;
			autoScrollEnabled = true;
		}

		if (scrollTimeout) {
			clearTimeout(scrollTimeout);
		}

		scrollTimeout = setTimeout(() => {
			if (isAtBottom) {
				userScrolledUp = false;
				autoScrollEnabled = true;
			}
		}, AUTO_SCROLL_INTERVAL);

		lastScrollTop = scrollTop;
	}

	async function handleSendMessage(
		message: string,
		files?: ChatUploadedFile[],
		onAccepted?: (conversationId?: string) => void | Promise<void>
	): Promise<boolean> {
		const owner = activeConversation()?.id;
		const result = files
			? await parseFilesToMessageExtras(files, activeModelId ?? undefined)
			: undefined;

		if (!screenAlive || activeConversation()?.id !== owner) return false;

		if (result?.emptyFiles && result.emptyFiles.length > 0) {
			emptyFileNames = result.emptyFiles;
			showEmptyFileDialog = true;

			if (files) {
				const emptyFileNamesSet = new Set(result.emptyFiles);
				uploadedFiles = uploadedFiles.filter((file) => !emptyFileNamesSet.has(file.name));
			}
			return false;
		}

		const extras = result?.extras;

		// Enable autoscroll for user-initiated message sending
		if (!disableAutoScroll) {
			userScrolledUp = false;
			autoScrollEnabled = true;
		}
		let accepted = false;
		await chatStore.sendMessage(message, extras, async (conversationId) => {
			accepted = true;
			await onAccepted?.(conversationId);
		});
		if (screenAlive) scrollChatToBottom();

		return accepted;
	}

	async function processFiles(files: File[]) {
		const ownerDraft = getChatDraft(draftKey);
		const appendToOwner = ownerDraft.captureFileAppender();
		const generallySupported: File[] = [];
		const generallyUnsupported: File[] = [];

		for (const file of files) {
			if (isFileTypeSupported(file.name, file.type)) {
				generallySupported.push(file);
			} else {
				generallyUnsupported.push(file);
			}
		}

		// Use model-specific capabilities for file validation
		const capabilities = { hasVision: hasVisionModality, hasAudio: hasAudioModality };
		const { supportedFiles, unsupportedFiles, modalityReasons } = filterFilesByModalities(
			generallySupported,
			capabilities
		);

		const allUnsupportedFiles = [...generallyUnsupported, ...unsupportedFiles];

		if (allUnsupportedFiles.length > 0) {
			const supportedTypes: string[] = ['text files', 'PDFs'];

			if (hasVisionModality) supportedTypes.push('images');
			if (hasAudioModality) supportedTypes.push('audio files');

			fileErrorData = {
				generallyUnsupported,
				modalityUnsupported: unsupportedFiles,
				modalityReasons,
				supportedTypes
			};
			showFileErrorDialog = true;
		}

		if (supportedFiles.length > 0) {
			const processed = await processFilesToChatUploaded(
				supportedFiles,
				activeModelId ?? undefined
			);
			if (screenAlive) {
				uploadedFiles = [...uploadedFiles, ...processed];
			} else {
				await ownerDraft.loaded;
				appendToOwner(processed);
			}
		}
	}

	function scrollChatToBottom(behavior: ScrollBehavior = 'smooth') {
		if (disableAutoScroll) return;

		chatScrollContainer?.scrollTo({
			top: chatScrollContainer?.scrollHeight,
			behavior
		});
	}

	/**
	 * OPENING A CONVERSATION LANDS AT THE END OF IT.
	 *
	 * A single scroll 50ms after mount was not enough and the symptom was
	 * having to scroll down on every chat. The messages come out of Dexie
	 * asynchronously and the pictures in them are h-80 tiles decoded later
	 * still, so at 50ms the container is a fraction of its eventual height and
	 * "the bottom" is somewhere near the top of the real transcript.
	 *
	 * Pin to the bottom until the content stops growing instead of guessing a
	 * delay: a ResizeObserver on the scrolling content re-scrolls on every
	 * height change, and it lets go the moment the reader scrolls up or after
	 * the transcript has been still for a beat.
	 */
	let pinTimer: ReturnType<typeof setTimeout> | undefined;
	let pinObserver: ResizeObserver | undefined;

	function releasePin() {
		clearTimeout(pinTimer);
		pinTimer = undefined;
		pinObserver?.disconnect();
		pinObserver = undefined;
	}

	function pinToBottom() {
		if (disableAutoScroll || typeof ResizeObserver === 'undefined') {
			setTimeout(() => scrollChatToBottom('instant'), INITIAL_SCROLL_DELAY);
			return;
		}
		releasePin();
		userScrolledUp = false;
		autoScrollEnabled = true;

		const settle = () => {
			clearTimeout(pinTimer);
			// Still for this long means the transcript has finished arriving.
			pinTimer = setTimeout(releasePin, PIN_SETTLE_MS);
		};

		requestAnimationFrame(() => {
			const target = chatScrollContainer;
			if (!target) return;
			scrollChatToBottom('instant');
			pinObserver = new ResizeObserver(() => {
				// A reader who has scrolled away owns the viewport from then on.
				if (userScrolledUp) {
					releasePin();
					return;
				}
				scrollChatToBottom('instant');
				settle();
			});
			// The content, not the viewport: the viewport's height never changes.
			for (const child of Array.from(target.children)) pinObserver.observe(child);
			settle();
		});
	}

	afterNavigate(() => {
		pinToBottom();
	});

	// SWITCHING CONVERSATIONS IS NOT ALWAYS A NAVIGATION. Picking a chat in the
	// sidebar can swap the message list under the same route, and afterNavigate
	// does not fire for that.
	$effect(() => {
		const id = activeConversation()?.id;
		if (!id) return;
		untrack(() => pinToBottom());
	});

	onMount(() => {
		pinToBottom();

		const pendingDraft = chatStore.consumePendingDraft();
		if (pendingDraft) {
			initialMessage = pendingDraft.message;
			uploadedFiles = pendingDraft.files;
		}
	});

	$effect(() => {
		if (disableAutoScroll) {
			autoScrollEnabled = false;
			if (scrollInterval) {
				clearInterval(scrollInterval);
				scrollInterval = undefined;
			}
			return;
		}

		if (isCurrentConversationLoading && autoScrollEnabled) {
			scrollInterval = setInterval(scrollChatToBottom, AUTO_SCROLL_INTERVAL);
		} else if (scrollInterval) {
			clearInterval(scrollInterval);
			scrollInterval = undefined;
		}
	});
</script>

{#if isDragOver}
	<ChatScreenDragOverlay />
{/if}

<svelte:window onkeydown={handleKeydown} />

<div class="flex h-full">
	<div class="relative min-w-0 flex-1">
		<ChatScreenHeader />

		{#if !isEmpty}
			<div
				bind:this={chatScrollContainer}
				aria-label="Chat interface with file drop zone"
				class="flex h-full flex-col overflow-y-auto px-4 md:px-6"
				ondragenter={handleDragEnter}
				ondragleave={handleDragLeave}
				ondragover={handleDragOver}
				ondrop={handleDrop}
				onscroll={handleScroll}
				role="main"
			>
				<ChatMessages
					class="mb-16 md:mb-24"
					messages={activeMessages()}
					onUserAction={() => {
						if (!disableAutoScroll) {
							userScrolledUp = false;
							autoScrollEnabled = true;
							scrollChatToBottom();
						}
					}}
				/>

				<div
					class="pointer-events-none sticky right-0 bottom-0 left-0 mt-auto"
					in:slide={{ duration: 150, axis: 'y' }}
				>
					<ChatScreenProcessingInfo />

					{#if hasPropsError}
						<div
							class="pointer-events-auto mx-auto mb-4 max-w-[48rem] px-1"
							in:fly={{ y: 10, duration: 250 }}
						>
							<Alert.Root variant="destructive">
								<AlertTriangle class="h-4 w-4" />
								<Alert.Title class="flex items-center justify-between">
									<span>Server unavailable</span>
									<button
										onclick={() => serverStore.fetch()}
										disabled={isServerLoading}
										class="flex items-center gap-1.5 rounded-lg bg-destructive/20 px-2 py-1 text-xs font-medium hover:bg-destructive/30 disabled:opacity-50"
									>
										<RefreshCw class="h-3 w-3 {isServerLoading ? 'animate-spin' : ''}" />
										{isServerLoading ? 'Retrying...' : 'Retry'}
									</button>
								</Alert.Title>
								<Alert.Description>{serverError()}</Alert.Description>
							</Alert.Root>
						</div>
					{/if}

					{#if command}
						<p
							class="pointer-events-auto mb-2 whitespace-pre-line text-center text-xs text-muted-foreground"
							data-testid="command-notice"
						>
							{command}
						</p>
					{/if}

					{#if compaction}
						<p
							class="pointer-events-auto mb-2 text-center text-xs text-muted-foreground"
							data-testid="compaction-notice"
						>
							Context compacted: {compaction.summarized} earlier
							{compaction.summarized === 1 ? 'message' : 'messages'} summarized to fit
							{compaction.budget.toLocaleString()} tokens. Your transcript is unchanged.
						</p>
					{/if}

					<div class="conversation-chat-form pointer-events-auto rounded-t-3xl pb-4">
						<ChatForm
							disabled={hasPropsError || isEditing()}
							{initialMessage}
							{draftKey}
							isLoading={isCurrentConversationLoading}
							onFileRemove={handleFileRemove}
							onFileUpload={handleFileUpload}
							onSend={handleSendMessage}
							onStop={() => chatStore.stopGeneration()}
							onSystemPromptAdd={handleSystemPromptAdd}
							showHelperText={false}
							bind:uploadedFiles
						/>
					</div>
				</div>
			</div>
		{:else if isServerLoading}
			<!-- Server Loading State -->
			<ServerLoadingSplash />
		{:else}
			<div
				aria-label="Welcome screen with file drop zone"
				class="flex h-full items-center justify-center"
				ondragenter={handleDragEnter}
				ondragleave={handleDragLeave}
				ondragover={handleDragOver}
				ondrop={handleDrop}
				role="main"
			>
				<div class="w-full max-w-[48rem] px-4">
					<!-- THE CAPABILITY IS THE SUBTITLE NOW.
					     There used to be three lines here: a headline, a generic
					     "type a message or upload files to get started", and the one
					     sentence that describes what this product does differently,
					     set smallest and last. The generic line is gone and the
					     render-and-self-check sentence has the subtitle's weight. -->
					<div class="mb-8 text-center" in:fade={{ duration: 300 }}>
						<h1 class="mb-3 text-3xl font-semibold tracking-tight">llama.cpp</h1>

						{#if canDraw || canFilm}
							<p class="text-[15px] text-muted-foreground" data-testid="welcome-capabilities">
								Ask for {canDraw && canFilm
									? 'a picture or a clip'
									: canDraw
										? 'a picture'
										: 'a clip'} and it will render {canDraw && canFilm ? 'one' : 'it'}, look at
								the result, and fix it if it falls short.
							</p>
						{:else}
							<p class="text-[15px] text-muted-foreground">
								{serverStore.props?.modalities?.audio
									? 'Record audio, type a message '
									: 'Type a message'} or upload files to get started
							</p>
						{/if}
					</div>

					{#if hasPropsError}
						<div class="mb-4" in:fly={{ y: 10, duration: 250 }}>
							<Alert.Root variant="destructive">
								<AlertTriangle class="h-4 w-4" />
								<Alert.Title class="flex items-center justify-between">
									<span>Server unavailable</span>
									<button
										onclick={() => serverStore.fetch()}
										disabled={isServerLoading}
										class="flex items-center gap-1.5 rounded-lg bg-destructive/20 px-2 py-1 text-xs font-medium hover:bg-destructive/30 disabled:opacity-50"
									>
										<RefreshCw class="h-3 w-3 {isServerLoading ? 'animate-spin' : ''}" />
										{isServerLoading ? 'Retrying...' : 'Retry'}
									</button>
								</Alert.Title>
								<Alert.Description>{serverError()}</Alert.Description>
							</Alert.Root>
						</div>
					{/if}

					{#if compaction}
						<p
							class="mb-2 text-center text-xs text-muted-foreground"
							data-testid="compaction-notice"
						>
							Context compacted: {compaction.summarized} earlier
							{compaction.summarized === 1 ? 'message' : 'messages'} summarized to fit
							{compaction.budget.toLocaleString()} tokens. Your transcript is unchanged.
						</p>
					{/if}

					<div in:fly={{ y: 10, duration: 250, delay: hasPropsError ? 0 : 300 }}>
						<ChatForm
							disabled={hasPropsError}
							{initialMessage}
							{draftKey}
							isLoading={isCurrentConversationLoading}
							onFileRemove={handleFileRemove}
							onFileUpload={handleFileUpload}
							onSend={handleSendMessage}
							onStop={() => chatStore.stopGeneration()}
							onSystemPromptAdd={handleSystemPromptAdd}
							showHelperText={true}
							bind:uploadedFiles
						/>

						{#if starters.length > 0 && !hasPropsError}
							<div
								class="mt-4 flex flex-wrap justify-center gap-2"
								data-testid="welcome-starters"
							>
								{#each starters as starter (starter)}
									<button
										type="button"
										onclick={() => (initialMessage = starter)}
										class="max-w-full truncate rounded-full border border-border/70 px-3 py-1.5 text-xs text-muted-foreground transition-colors hover:border-border hover:bg-accent hover:text-accent-foreground"
									>
										{starter}
									</button>
								{/each}
							</div>
						{/if}
					</div>
				</div>
			</div>
		{/if}
	</div>
	<!-- /relative min-w-0 flex-1 -->

	<ChatConfigSidebar />
</div>
<!-- /flex h-full -->

<!-- File Upload Error Alert Dialog -->
<AlertDialog.Root bind:open={showFileErrorDialog}>
	<AlertDialog.Portal>
		<AlertDialog.Overlay />

		<AlertDialog.Content class="flex max-w-md flex-col">
			<AlertDialog.Header>
				<AlertDialog.Title>File Upload Error</AlertDialog.Title>

				<AlertDialog.Description class="text-sm text-muted-foreground">
					Some files cannot be uploaded with the current model.
				</AlertDialog.Description>
			</AlertDialog.Header>

			<div class="!max-h-[50vh] min-h-0 flex-1 space-y-4 overflow-y-auto">
				{#if fileErrorData.generallyUnsupported.length > 0}
					<div class="space-y-2">
						<h4 class="text-sm font-medium text-destructive">Unsupported File Types</h4>

						<div class="space-y-1">
							{#each fileErrorData.generallyUnsupported as file (file.name)}
								<div class="rounded-md bg-destructive/10 px-3 py-2">
									<p class="font-mono text-sm break-all text-destructive">
										{file.name}
									</p>

									<p class="mt-1 text-xs text-muted-foreground">File type not supported</p>
								</div>
							{/each}
						</div>
					</div>
				{/if}

				{#if fileErrorData.modalityUnsupported.length > 0}
					<div class="space-y-2">
						<div class="space-y-1">
							{#each fileErrorData.modalityUnsupported as file (file.name)}
								<div class="rounded-md bg-destructive/10 px-3 py-2">
									<p class="font-mono text-sm break-all text-destructive">
										{file.name}
									</p>

									<p class="mt-1 text-xs text-muted-foreground">
										{fileErrorData.modalityReasons[file.name] || 'Not supported by current model'}
									</p>
								</div>
							{/each}
						</div>
					</div>
				{/if}
			</div>

			<div class="rounded-md bg-muted/50 p-3">
				<h4 class="mb-2 text-sm font-medium">This model supports:</h4>

				<p class="text-sm text-muted-foreground">
					{fileErrorData.supportedTypes.join(', ')}
				</p>
			</div>

			<AlertDialog.Footer>
				<AlertDialog.Action onclick={() => (showFileErrorDialog = false)}>
					Got it
				</AlertDialog.Action>
			</AlertDialog.Footer>
		</AlertDialog.Content>
	</AlertDialog.Portal>
</AlertDialog.Root>

<DialogConfirmation
	bind:open={showDeleteDialog}
	title="Delete Conversation"
	description="Are you sure you want to delete this conversation? This action cannot be undone and will permanently remove all messages in this conversation."
	confirmText="Delete"
	cancelText="Cancel"
	variant="destructive"
	icon={Trash2}
	onConfirm={handleDeleteConfirm}
	onCancel={() => (showDeleteDialog = false)}
/>

<DialogEmptyFileAlert
	bind:open={showEmptyFileDialog}
	emptyFiles={emptyFileNames}
	onOpenChange={(open) => {
		if (!open) {
			emptyFileNames = [];
		}
	}}
/>

<DialogChatError
	message={activeErrorDialog?.message ?? ''}
	contextInfo={activeErrorDialog?.contextInfo}
	onOpenChange={handleErrorDialogOpenChange}
	open={Boolean(activeErrorDialog)}
	type={activeErrorDialog?.type ?? 'server'}
/>

<style>
	.conversation-chat-form {
		position: relative;

		&::after {
			content: '';
			position: absolute;
			bottom: 0;
			z-index: -1;
			left: 0;
			right: 0;
			width: 100%;
			height: 2.375rem;
			background-color: var(--background);
		}
	}
</style>
