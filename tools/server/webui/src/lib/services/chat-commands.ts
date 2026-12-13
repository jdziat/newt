/**
 * SLASH COMMANDS THE COMPOSER RUNS INSTEAD OF SENDING.
 *
 * Kept apart from the store so the grammar is testable on its own, and kept
 * deliberately small: a command is the WHOLE message or it is not a command.
 * "/compact this for me" is a sentence a user might mean literally, and
 * guessing at intent inside prose is how a chat box starts eating text.
 */

export type ChatCommandName = 'compact' | 'help';

export interface ChatCommand {
	name: ChatCommandName;
	/** Whatever followed the command word, trimmed. Empty when there was none. */
	argument: string;
}

interface CommandSpec {
	name: ChatCommandName;
	/** What the command line shows the user. */
	summary: string;
	/** Accepted spellings, without the leading slash. */
	aliases: string[];
}

export const CHAT_COMMANDS: CommandSpec[] = [
	{
		name: 'compact',
		summary: 'Summarize the earlier turns so the conversation fits the window',
		aliases: ['compact', 'compress']
	},
	{ name: 'help', summary: 'List the commands', aliases: ['help', 'commands'] }
];

/**
 * A command, or null when the text is an ordinary message.
 *
 * Only a message whose FIRST character is a slash is considered, and only when
 * the word that follows is one we know: an unknown `/thing` is sent as text,
 * because refusing to send it would be worse than sending it.
 */
export function parseChatCommand(text: string): ChatCommand | null {
	const trimmed = (text ?? '').trim();
	if (!trimmed.startsWith('/')) return null;

	const [word, ...rest] = trimmed.slice(1).split(/\s+/);
	const lowered = (word ?? '').toLowerCase();
	if (!lowered) return null;

	const spec = CHAT_COMMANDS.find((c) => c.aliases.includes(lowered));
	if (!spec) return null;

	return { name: spec.name, argument: rest.join(' ').trim() };
}

/** The `/help` body, built from the same table the parser reads. */
export function chatCommandHelp(): string {
	return CHAT_COMMANDS.map((c) => `**/${c.aliases[0]}** ${c.summary}`).join('\n');
}
