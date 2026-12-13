export const AUTO_SCROLL_INTERVAL = 100;
export const INITIAL_SCROLL_DELAY = 50;
export const AUTO_SCROLL_AT_BOTTOM_THRESHOLD = 10;

/**
 * How long the transcript must stop growing before the open-a-chat scroll pin
 * lets go. Long enough to cover a late image decode, short enough that it is
 * never fighting the reader.
 */
export const PIN_SETTLE_MS = 400;
