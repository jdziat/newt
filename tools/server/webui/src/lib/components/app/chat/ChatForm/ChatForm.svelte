<script lang="ts">
	import { afterNavigate } from '$app/navigation';
	import {
		ChatAttachmentsList,
		ChatFormActions,
		ChatFormFileInputInvisible,
		ChatFormHelperText,
		ChatFormTextarea
	} from '$lib/components/app';
	import { INPUT_CLASSES } from '$lib/constants/input-classes';
	import { SETTING_CONFIG_DEFAULT } from '$lib/constants/settings-config';
	import { config } from '$lib/stores/settings.svelte';
	import { modelOptions, selectedModelId } from '$lib/stores/models.svelte';
	import { isRouterMode } from '$lib/stores/server.svelte';
	import { chatStore } from '$lib/stores/chat.svelte';
	import { activeMessages } from '$lib/stores/conversations.svelte';
	import { MimeTypeText } from '$lib/enums';
	import { isIMEComposing, parseClipboardContent } from '$lib/utils';
	import {
		AudioRecorder,
		convertToWav,
		createAudioFile,
		isAudioRecordingSupported
	} from '$lib/utils/browser-only';
	import { onMount, onDestroy, untrack } from 'svelte';
	import { getChatDraft, moveNewChatDraft } from '$lib/services/chat-draft.svelte';

	interface Props {
		class?: string;
		disabled?: boolean;
		initialMessage?: string;
		draftKey?: string;
		isLoading?: boolean;
		onFileRemove?: (fileId: string) => void;
		onFileUpload?: (files: File[]) => void;
		onSend?: (
			message: string,
			files?: ChatUploadedFile[],
			onAccepted?: (conversationId?: string) => void | Promise<void>
		) => Promise<boolean>;
		onStop?: () => void;
		onSystemPromptAdd?: (draft: { message: string; files: ChatUploadedFile[] }) => void;
		showHelperText?: boolean;
		uploadedFiles?: ChatUploadedFile[];
	}

	let {
		class: className,
		disabled = false,
		initialMessage = '',
		draftKey,
		isLoading = false,
		onFileRemove,
		onFileUpload,
		onSend,
		onStop,
		onSystemPromptAdd,
		showHelperText = true,
		uploadedFiles = $bindable([])
	}: Props = $props();

	let audioRecorder: AudioRecorder | undefined;
	let chatFormActionsRef: ChatFormActions | undefined = $state(undefined);
	let currentConfig = $derived(config());
	let fileInputRef: ChatFormFileInputInvisible | undefined = $state(undefined);
	let isRecording = $state(false);
	let message = $state(initialMessage);
	const savedDraft = getChatDraft(draftKey);
	let draftReady = $state(!draftKey);
	let alive = true;
	onDestroy(() => {
		alive = false;
		if (unsentDraft && savedDraft.pending) savedDraft.recover(savedDraft.pending.id);
	});
	if (draftKey) {
		void savedDraft.loaded.then(() => {
			if (!alive) return;
			message = savedDraft.message || initialMessage;
			uploadedFiles = savedDraft.files.length ? savedDraft.files : uploadedFiles;
			draftReady = true;
		});
	}
	$effect(() => {
		if (!draftReady || !draftKey) return;
		const value = { message, files: [...uploadedFiles] };
		untrack(() => {
			void savedDraft.update(value);
		});
	});
	$effect(() => {
		const revision = savedDraft.recoveryVersion;
		if (revision)
			untrack(() => {
				message = savedDraft.message;
				uploadedFiles = [...savedDraft.files];
			});
	});
	let isSubmitting = $state(false);
	let sendError = $state('');
	let unsentDraft = $state<{ message: string; files: ChatUploadedFile[] } | null>(null);
	let pasteLongTextToFileLength = $derived.by(() => {
		const n = Number(currentConfig.pasteLongTextToFileLen);
		return Number.isNaN(n) ? Number(SETTING_CONFIG_DEFAULT.pasteLongTextToFileLen) : n;
	});
	let previousIsLoading = $state(isLoading);
	let previousInitialMessage = $state(initialMessage);
	let recordingSupported = $state(false);
	let textareaRef: ChatFormTextarea | undefined = $state(undefined);

	// Sync message when initialMessage prop changes (e.g., after draft restoration)
	$effect(() => {
		if (initialMessage !== previousInitialMessage) {
			message = initialMessage;
			previousInitialMessage = initialMessage;
		}
	});

	function handleSystemPromptClick() {
		onSystemPromptAdd?.({ message, files: uploadedFiles });
	}

	// Check if model is selected (in ROUTER mode)
	let conversationModel = $derived(
		chatStore.getConversationModel(activeMessages() as DatabaseMessage[])
	);
	let isRouter = $derived(isRouterMode());
	let hasModelSelected = $derived(!isRouter || !!conversationModel || !!selectedModelId());

	// Get active model ID for capability detection
	let activeModelId = $derived.by(() => {
		const options = modelOptions();

		if (!isRouter) {
			return options.length > 0 ? options[0].model : null;
		}

		// First try user-selected model
		const selectedId = selectedModelId();
		if (selectedId) {
			const model = options.find((m) => m.id === selectedId);
			if (model) return model.model;
		}

		// Fallback to conversation model
		if (conversationModel) {
			const model = options.find((m) => m.model === conversationModel);
			if (model) return model.model;
		}

		return null;
	});

	function checkModelSelected(): boolean {
		if (!hasModelSelected) {
			// Open the model selector
			chatFormActionsRef?.openModelSelector();
			return false;
		}

		return true;
	}

	function handleFileSelect(files: File[]) {
		onFileUpload?.(files);
	}

	function handleFileUpload() {
		fileInputRef?.click();
	}

	function handleKeydown(event: KeyboardEvent) {
		if (event.key === 'Enter' && !event.shiftKey && !isIMEComposing(event)) {
			event.preventDefault();
			void sendMessage();
		}
	}

	function handlePaste(event: ClipboardEvent) {
		if (!event.clipboardData) return;

		const files = Array.from(event.clipboardData.items)
			.filter((item) => item.kind === 'file')
			.map((item) => item.getAsFile())
			.filter((file): file is File => file !== null);

		if (files.length > 0) {
			event.preventDefault();
			onFileUpload?.(files);

			return;
		}

		const text = event.clipboardData.getData(MimeTypeText.PLAIN);

		if (text.startsWith('"')) {
			const parsed = parseClipboardContent(text);

			if (parsed.textAttachments.length > 0) {
				event.preventDefault();

				message = parsed.message;

				const attachmentFiles = parsed.textAttachments.map(
					(att) =>
						new File([att.content], att.name, {
							type: MimeTypeText.PLAIN
						})
				);

				onFileUpload?.(attachmentFiles);

				setTimeout(() => {
					textareaRef?.focus();
				}, 10);

				return;
			}
		}

		if (
			text.length > 0 &&
			pasteLongTextToFileLength > 0 &&
			text.length > pasteLongTextToFileLength
		) {
			event.preventDefault();

			const textFile = new File([text], 'Pasted', {
				type: MimeTypeText.PLAIN
			});

			onFileUpload?.([textFile]);
		}
	}

	async function handleMicClick() {
		if (!audioRecorder || !recordingSupported) {
			console.warn('Audio recording not supported');

			return;
		}

		if (isRecording) {
			try {
				const audioBlob = await audioRecorder.stopRecording();
				const wavBlob = await convertToWav(audioBlob);
				const audioFile = createAudioFile(wavBlob);

				onFileUpload?.([audioFile]);
				isRecording = false;
			} catch (error) {
				console.error('Failed to stop recording:', error);
				isRecording = false;
			}
		} else {
			try {
				await audioRecorder.startRecording();
				isRecording = true;
			} catch (error) {
				console.error('Failed to start recording:', error);
			}
		}
	}

	function handleStop() {
		onStop?.();
	}

	function handleSubmit(event: SubmitEvent) {
		event.preventDefault();
		void sendMessage();
	}

	async function sendMessage() {
		if (
			(!message.trim() && uploadedFiles.length === 0) ||
			disabled ||
			!draftReady ||
			(draftKey && savedDraft.pending !== null) ||
			isLoading ||
			isSubmitting ||
			unsentDraft
		)
			return;

		// Check if model is selected first
		if (!checkModelSelected()) return;

		// Lock synchronously, before attachment conversion can yield in onSend.
		isSubmitting = true;
		sendError = '';
		const draft = { message, files: [...uploadedFiles] };
		const pendingId = draftKey ? savedDraft.begin(draft) : undefined;
		let accepted = false;
		const acknowledge = async (conversationId?: string) => {
			if (accepted) return;
			accepted = true;
			if (pendingId) {
				savedDraft.accept(pendingId);
				await savedDraft.flush();
			}
			if (draftKey === 'new-chat' && conversationId) await moveNewChatDraft(conversationId);
		};
		message = '';
		uploadedFiles = [];
		textareaRef?.resetHeight();

		let success = false;
		try {
			success = draftKey
				? (await onSend?.(draft.message.trim(), draft.files, acknowledge)) === true
				: (await onSend?.(draft.message.trim(), draft.files)) === true;
			if (success) await acknowledge();
		} catch {
			// A rejected attachment conversion must recover the same draft as false.
		} finally {
			isSubmitting = false;
			if (!success && !accepted) {
				if (!alive) {
					if (pendingId) savedDraft.recover(pendingId);
					return;
				}
				sendError = 'Your message wasn’t sent.';
				if (message === '' && uploadedFiles.length === 0) {
					message = draft.message;
					uploadedFiles = draft.files;
					if (pendingId) {
						savedDraft.accept(pendingId);
						void savedDraft.update(draft);
					}
				} else {
					// Keep typing/uploads made during the request. Retain the failed
					// message separately until the user explicitly brings it back.
					unsentDraft = draft;
				}
			}
		}
	}

	function recoverUnsentDraft() {
		if (!unsentDraft) return;
		message = [unsentDraft.message, message].filter(Boolean).join('\n\n');
		const currentIds = new Set(uploadedFiles.map((file) => file.id));
		uploadedFiles = [
			...unsentDraft.files.filter((file) => !currentIds.has(file.id)),
			...uploadedFiles
		];
		unsentDraft = null;
		if (savedDraft.pending) savedDraft.accept(savedDraft.pending.id);
		sendError = '';
		textareaRef?.focus();
	}

	onMount(() => {
		setTimeout(() => textareaRef?.focus(), 10);
		recordingSupported = isAudioRecordingSupported();
		audioRecorder = new AudioRecorder();
	});

	afterNavigate(() => {
		setTimeout(() => textareaRef?.focus(), 10);
	});

	$effect(() => {
		if (previousIsLoading && !isLoading) {
			setTimeout(() => textareaRef?.focus(), 10);
		}

		previousIsLoading = isLoading;
	});
</script>

<ChatFormFileInputInvisible bind:this={fileInputRef} onFileSelect={handleFileSelect} />

<form
	onsubmit={handleSubmit}
	class="{INPUT_CLASSES} border-radius-bottom-none mx-auto max-w-[48rem] overflow-hidden rounded-3xl backdrop-blur-md {disabled
		? 'cursor-not-allowed opacity-60'
		: ''} {className}"
	data-slot="chat-form"
	aria-busy={isSubmitting && !isLoading}
>
	{#if savedDraft.error}
		<div role="alert" class="px-5 pt-3 text-sm text-destructive">
			<p>{savedDraft.error}</p>
			<button type="button" class="underline underline-offset-4" onclick={() => savedDraft.retry()}
				>Retry saving draft</button
			>
		</div>
	{/if}
	{#if sendError}
		<div role="alert" class="px-5 pt-3 text-sm text-destructive">
			<p>
				{sendError}
				{unsentDraft ? 'Your new draft is unchanged.' : 'Your draft is ready to try again.'}
			</p>
			{#if unsentDraft}
				<button
					type="button"
					class="mt-1 underline underline-offset-4"
					onclick={recoverUnsentDraft}
				>
					Add unsent message to draft
				</button>
			{/if}
		</div>
	{:else if isSubmitting && !isLoading}
		<p role="status" class="px-5 pt-3 text-sm text-muted-foreground">Preparing message…</p>
	{/if}
	<ChatAttachmentsList
		bind:uploadedFiles
		{onFileRemove}
		limitToSingleRow
		class="py-5"
		style="scroll-padding: 1rem;"
		activeModelId={activeModelId ?? undefined}
	/>

	<div
		class="flex-column relative min-h-[48px] items-center rounded-3xl px-5 py-3 shadow-sm transition-all focus-within:shadow-md"
		onpaste={handlePaste}
	>
		<ChatFormTextarea
			bind:this={textareaRef}
			bind:value={message}
			onKeydown={handleKeydown}
			disabled={disabled || !draftReady}
		/>

		<ChatFormActions
			bind:this={chatFormActionsRef}
			canSend={draftReady &&
				!savedDraft.pending &&
				!isSubmitting &&
				!unsentDraft &&
				(message.trim().length > 0 || uploadedFiles.length > 0)}
			hasText={message.trim().length > 0}
			disabled={disabled || !draftReady}
			{isLoading}
			{isRecording}
			{uploadedFiles}
			onFileUpload={handleFileUpload}
			onMicClick={handleMicClick}
			onStop={handleStop}
			onSystemPromptClick={handleSystemPromptClick}
		/>
	</div>
</form>

<ChatFormHelperText show={showHelperText} />
