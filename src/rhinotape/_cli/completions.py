"""Shell completion script generators for bash, zsh, and fish."""

from __future__ import annotations

from collections.abc import Sequence

SUPPORTED_SHELLS: tuple[str, ...] = ("bash", "zsh", "fish")


def _bash_completions(commands: Sequence[str]) -> str:
    cmd_list = " ".join(commands)
    return (
        "# Bash completion for rhinotape\n"
        '# Enable via: eval "$(rhinotape completions bash)"\n'
        "_rhinotape_completions() {\n"
        "  local cur prev\n"
        '  cur="${COMP_WORDS[COMP_CWORD]}"\n'
        '  prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
        "  if [[ ${COMP_CWORD} -eq 1 ]]; then\n"
        f'    COMPREPLY=( $(compgen -W "{cmd_list} --help --version" -- "${{cur}}") )\n'
        "    return 0\n"
        "  fi\n"
        '  if [[ "${cur}" == -* ]]; then\n'
        '    COMPREPLY=( $(compgen -W "--help --json --markdown --output --encryption-key" '
        '-- "${cur}") )\n'
        "    return 0\n"
        "  fi\n"
        '  COMPREPLY=( $(compgen -f -- "${cur}") )\n'
        "}\n"
        "complete -o default -F _rhinotape_completions rhinotape\n"
    )


def _zsh_completions(commands: Sequence[str]) -> str:
    entries = "\n".join(f"    '{cmd}'" for cmd in commands)
    return (
        "#compdef rhinotape\n"
        "# Zsh completion for rhinotape\n"
        '# Enable via: eval "$(rhinotape completions zsh)"\n'
        "_rhinotape() {\n"
        "  local -a commands\n"
        "  commands=(\n"
        f"{entries}\n"
        "  )\n"
        "  if (( CURRENT == 2 )); then\n"
        "    _describe 'command' commands\n"
        "    return\n"
        "  fi\n"
        "  _files\n"
        "}\n"
        "compdef _rhinotape rhinotape\n"
    )


def _fish_completions(commands: Sequence[str]) -> str:
    lines = [
        "# Fish completion for rhinotape",
        "# Enable via: rhinotape completions fish | source",
        "complete -c rhinotape -n '__fish_use_subcommand' -l version -d 'Show version'",
        "complete -c rhinotape -n '__fish_use_subcommand' -s h -l help -d 'Show help'",
    ]
    for cmd in commands:
        lines.append(f"complete -c rhinotape -f -n '__fish_use_subcommand' -a '{cmd}'")
    return "\n".join(lines) + "\n"


def render_completions(shell: str, *, commands: Sequence[str]) -> str:
    """Render a shell completion script for bash, zsh, or fish."""
    normalized = shell.strip().lower()
    ordered = tuple(sorted(set(commands)))
    if normalized == "bash":
        return _bash_completions(ordered)
    if normalized == "zsh":
        return _zsh_completions(ordered)
    if normalized == "fish":
        return _fish_completions(ordered)
    raise ValueError(
        f"Unsupported shell {shell!r}; expected one of: {', '.join(SUPPORTED_SHELLS)}."
    )
