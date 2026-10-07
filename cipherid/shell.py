"""
Interactive cipherid shell.

    bin/cipherid            # or: bin/cipherid shell

Type or paste a ciphertext to identify it, or use the commands below
(`help` lists them). The model is loaded once, so each answer is quick.
"""

from __future__ import annotations

import cmd
import shlex
import sys

import numpy as np

from cipherid.ciphers import CIPHERS, CLOSED_SET, OPEN_SET, to_codes, to_text
from cipherid.tool import _fmt, identify, load

_TTY = sys.stdout.isatty()
BOLD, DIM, RESET = ("\033[1m", "\033[2m", "\033[0m") if _TTY else ("", "", "")

BANNER = f"""{BOLD}cipherid{RESET} -- identify the cipher behind a short message.

  paste a ciphertext                  identify it
  encrypt <family> <message>          encrypt with a random key (then `id` to identify it)
  grow [text]                         watch the verdict as letters are added
  families                            list known and unseen-in-training families
  help, quit
"""


class CipherShell(cmd.Cmd):
    prompt = f"{BOLD}cipherid>{RESET} " if _TTY else "cipherid> "
    intro = BANNER

    def __init__(self) -> None:
        super().__init__()
        print(f"{DIM}loading model...{RESET}", end="\r", flush=True)
        self.bundle = load()
        print(" " * 20, end="\r")
        self.last: str | None = None
        self.rng = np.random.default_rng()

    # ---- helpers ------------------------------------------------------
    def _text(self, arg: str) -> str | None:
        text = to_text(to_codes(arg)) if arg.strip() else self.last
        if not text:
            print("  nothing to identify yet -- paste a ciphertext or run `encrypt` first")
        return text

    def _identify(self, text: str, fast: bool = False) -> None:
        self.last = text
        r = identify(text, self.bundle, check_unknown=not fast)
        out = _fmt(r)
        if _TTY:
            out = out.replace(f"verdict: {r['verdict']}", f"verdict: {BOLD}{r['verdict']}{RESET}")
        print(out)

    # ---- commands -----------------------------------------------------
    def default(self, line: str) -> None:
        if line.strip() in ("EOF",):
            return self.do_quit("")
        text = self._text(line)
        if text:
            self._identify(text)

    def emptyline(self) -> None:
        pass

    def do_id(self, arg: str) -> None:
        """id [text]      identify text (default: the last ciphertext)"""
        text = self._text(arg)
        if text:
            self._identify(text)

    do_identify = do_id

    def do_fast(self, arg: str) -> None:
        """fast [text]    identify without the (slower) unknown-cipher check"""
        text = self._text(arg)
        if text:
            self._identify(text, fast=True)

    def do_encrypt(self, arg: str) -> None:
        """encrypt <family> <message>    encrypt with a random key; the result becomes the last ciphertext"""
        parts = shlex.split(arg)
        if len(parts) < 2 or parts[0] not in CIPHERS:
            print(f"  usage: encrypt <family> <message>   families: {', '.join(sorted(CIPHERS))}")
            return
        c = CIPHERS[parts[0]]
        pt = to_codes(" ".join(parts[1:]))
        if c.needs_even and len(pt) % 2:
            pt = np.append(pt, 23)                       # pad with X
        ct = to_text(c.encrypt(pt, c.random_key(self.rng)))
        self.last = ct
        print(f"  {ct}\n  {DIM}({len(ct)} letters -- type `id` to identify it){RESET}")

    def do_grow(self, arg: str) -> None:
        """grow [text] [step]    verdict as letters are added (default: last ciphertext, step 4)"""
        parts = arg.split()
        step = int(parts[-1]) if parts and parts[-1].isdigit() else 4
        text = self._text(" ".join(p for p in parts if not p.isdigit()))
        if not text:
            return
        self.last = text
        for L in list(range(step, len(text), step)) + [len(text)]:
            r = identify(text[:L], self.bundle, check_unknown=False, decrypt=False)
            probs = "  ".join(f"{k} {v:.2f}" for k, v in list(r.get("probs", {}).items())[:2])
            print(f"  {L:>4} letters  {r['verdict']:<20} {probs}")

    def do_families(self, arg: str) -> None:
        """families    list the families the model knows, and those held out of training"""
        print(f"  known:   {', '.join(CLOSED_SET)}")
        print(f"  unseen in training (should be flagged): {', '.join(OPEN_SET)}")

    def do_quit(self, arg: str) -> bool:
        """quit    leave the shell"""
        print()
        return True

    do_exit = do_quit
    do_EOF = do_quit


def main() -> None:
    try:
        CipherShell().cmdloop()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
