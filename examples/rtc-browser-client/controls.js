/** Enabled state of the buttons that act on a joined control channel. */

import { cancelBtn, disconnectBtn, sendControlEventBtn, sendTextBtn } from "./elements.js";

/** Enables or disables the buttons that act on a joined control channel. */
export function setControlsEnabled(enabled) {
  disconnectBtn.disabled = !enabled;
  sendTextBtn.disabled = !enabled;
  cancelBtn.disabled = !enabled;
  sendControlEventBtn.disabled = !enabled;
}
