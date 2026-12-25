#!/usr/bin/env bash
# Install the Antigravity blender-code-film skill into standard Antigravity/agent skill directories.
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for TARGET in "$HOME/.gemini/antigravity/skills/blender-code-film" "$HOME/.agents/skills/blender-code-film"; do
  mkdir -p "$(dirname "$TARGET")"
  rm -rf "$TARGET"
  cp -r "$DIR/skills/blender-code-film" "$TARGET"
  echo "Installed skill -> $TARGET"
done
echo "Done! Start a new Antigravity chat to use the blender-code-film skill."
