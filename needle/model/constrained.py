"""Lightweight schema constraints shared by host-driven inference backends."""

from __future__ import annotations

from enum import Enum, auto


class State(Enum):
    FREE = auto()
    NAME = auto()
    KEY = auto()
    AWAIT_VALUE = auto()
    VALUE = auto()


def build_token_strings(tokenizer):
    strings = []
    sp = tokenizer.sp
    for token_id in range(tokenizer.vocab_size):
        if sp.IsControl(token_id) or sp.IsUnknown(token_id):
            strings.append("")
        elif sp.IsByte(token_id):
            piece = sp.IdToPiece(token_id)
            try:
                value = int(piece[3:-1], 16) if piece.startswith("<0x") else ord(piece)
                strings.append(chr(value))
            except (ValueError, IndexError):
                strings.append("")
        else:
            strings.append(sp.IdToPiece(token_id).replace("\u2581", " "))
    return strings


class SchemaConstraint:
    """Constrain generated tool names, argument keys, and string enums."""

    def __init__(self, tools, tokenizer):
        self.names = []
        self.keys = {}
        self.enums = {}
        for tool in tools:
            name = tool.get("name")
            if not name:
                continue
            self.names.append(name)
            properties = (tool.get("parameters") or {}).get("properties") or {}
            self.keys[name] = list(properties)
            for key, schema in properties.items():
                values = schema.get("enum") if isinstance(schema, dict) else None
                if values and all(isinstance(value, str) for value in values):
                    self.enums[(name, key)] = list(values)

        self.token_strings = build_token_strings(tokenizer)
        self.by_first = {}
        for token_id, text in enumerate(self.token_strings):
            if text:
                self.by_first.setdefault(text[0], []).append(token_id)

        self.state = State.FREE
        self.text = ""
        self.prefix = ""
        self.current_name = ""
        self.current_key = ""
        self.used_keys = set()
        self.in_arguments = False
        self.arguments_depth = 0
        self.depth = 0
        self.in_string = False
        self.escaped = False
        self.expect_colon = False

    def _allowed_words(self):
        if self.state == State.NAME:
            return self.names
        if self.state == State.KEY:
            return self._allowed_words_for_key()
        if self.state == State.VALUE:
            return self.enums.get((self.current_name, self.current_key), [])
        return []

    @staticmethod
    def _walk_word(text, prefix, words):
        current = prefix
        for index, char in enumerate(text):
            if char == '"':
                return (current in words), text[index + 1:]
            current += char
            if not any(word.startswith(current) for word in words):
                return False, ""
        return True, None

    @staticmethod
    def _walk_value_open(text, words, colon_required):
        rest = text
        if colon_required:
            if not rest.startswith(":"):
                return False
            rest = rest[1:]
            if not rest:
                return True
        if not rest.startswith('"'):
            return False
        valid, _ = SchemaConstraint._walk_word(rest[1:], "", words)
        return valid

    def _valid_argument_continuation(self, text):
        """Reject a comma when it can only introduce an unknown/duplicate key."""
        if not text or text.startswith("}"):
            return True
        if not text.startswith(',"'):
            return False
        remaining = self._allowed_words_for_key()
        if not remaining:
            return False
        valid, _ = self._walk_word(text[2:], "", remaining)
        return valid

    def _allowed_words_for_key(self):
        return [key for key in self.keys.get(self.current_name, [])
                if key not in self.used_keys]

    def _valid_token(self, token_text):
        if self.expect_colon:
            words = self.enums.get((self.current_name, self.current_key))
            return True if not words else self._walk_value_open(token_text, words, True)
        if self.state == State.AWAIT_VALUE:
            words = self.enums.get((self.current_name, self.current_key), [])
            return self._walk_value_open(token_text, words, False)
        if self.state not in (State.NAME, State.KEY, State.VALUE):
            return True

        words = self._allowed_words()
        valid, tail = self._walk_word(token_text, self.prefix, words)
        if not valid or tail is None:
            return valid
        if self.state == State.VALUE:
            return self._valid_argument_continuation(tail)
        if self.state != State.KEY:
            return valid
        key = self.prefix
        for char in token_text:
            if char == '"':
                break
            key += char
        enum_words = self.enums.get((self.current_name, key))
        return True if not enum_words or not tail else self._walk_value_open(tail, enum_words, True)

    def allowed_token_ids(self):
        if not (self.expect_colon or self.state in
                (State.NAME, State.KEY, State.AWAIT_VALUE, State.VALUE)):
            return None

        if self.expect_colon:
            first_chars = [":"]
        elif self.state == State.AWAIT_VALUE:
            first_chars = ['"']
        else:
            words = self._allowed_words()
            suffixes = [word[len(self.prefix):] for word in words
                        if word.startswith(self.prefix)]
            first_chars = sorted({suffix[0] if suffix else '"' for suffix in suffixes})

        candidates = []
        for char in first_chars:
            candidates.extend(self.by_first.get(char, ()))
        valid = [token_id for token_id in candidates
                 if self._valid_token(self.token_strings[token_id])]
        return valid or None

    def update(self, token_id):
        for char in self.token_strings[token_id]:
            self._feed_char(char)

    def _feed_char(self, char):
        if self.state in (State.NAME, State.KEY, State.VALUE):
            if char == '"':
                if self.state == State.NAME:
                    self.current_name = self.prefix
                elif self.state == State.KEY:
                    self.current_key = self.prefix
                    self.used_keys.add(self.current_key)
                    self.expect_colon = ((self.current_name, self.current_key) in self.enums)
                self.prefix = ""
                self.state = State.FREE
            else:
                self.prefix += char
            self.text += char
            return

        if self.state == State.AWAIT_VALUE:
            if char == '"':
                self.text += char
                self.prefix = ""
                self.state = State.VALUE
                return
            self.state = State.FREE

        if self.expect_colon:
            self.expect_colon = False
            if char == ":":
                self.text += char
                self.state = State.AWAIT_VALUE
                return

        self.text += char
        if self.in_string:
            if self.escaped:
                self.escaped = False
            elif char == "\\":
                self.escaped = True
            elif char == '"':
                self.in_string = False
            return

        if char in "{[":
            self.depth += 1
        elif char in "}]":
            self.depth = max(0, self.depth - 1)
            if char == "}" and self.in_arguments and self.depth < self.arguments_depth:
                self.in_arguments = False
            return

        if self.text.endswith('"name":"') and not self.in_arguments:
            self.state, self.prefix = State.NAME, ""
            return
        if self.text.endswith('"arguments":{'):
            self.in_arguments = True
            self.arguments_depth = self.depth
            self.used_keys.clear()
            return
        if (self.in_arguments and self.depth == self.arguments_depth
                and self.text[-2:] in ('{"', ',"')):
            self.state, self.prefix = State.KEY, ""
            return
        if char == '"':
            index = len(self.text) - 2
            while index >= 0 and self.text[index].isspace():
                index -= 1
            if index >= 0 and self.text[index] == ":":
                self.in_string = True
