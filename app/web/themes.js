import { t } from "/i18n.js";

export function themeOptions() {
  return ["system", "dark", "light", "lake"].map((id) => [id, t(id === "system" ? "theme_system" : id)]);
}
