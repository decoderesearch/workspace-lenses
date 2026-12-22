"""Surface-form dedup of lens readouts (the secondary "deduped recall@10" view suggested in a
public submission).

A token's canonical form is its text, lowercased, without the leading characters that are not
letters or digits (whitespace, punctuation, symbols). So " Music", "music" and "/music" are one
form. The deduped rank of a hidden word is 1 + the number of distinct forms, other than the
word's own, among the tokens whose logit beats the best logit of any token of the word's form.
Tokens that Readout Filtering removes have logit -inf, so they never count. A token whose form is
empty (only punctuation or spaces, or a part of a UTF-8 character) is a form of its own.

This file needs only torch.
"""

from __future__ import annotations

import torch as t


def canon(text: str) -> str:
    """The canonical form of a token or a hidden word."""
    text = text.lower()
    i = 0
    while i < len(text) and not text[i].isalnum():
        i += 1
    return text[i:]


class Forms:
    """The canonical form of each token id of a vocabulary of decoded tokens."""

    def __init__(self, tokens: list[str]) -> None:
        index: dict[str, int] = {}
        ids = []
        for n, text in enumerate(tokens):
            form = canon(text)
            # An empty form is a form of its own: a unique key that no text can have.
            ids.append(index.setdefault(form if form else f"\0{n}", len(index)))
        self.index = index
        self.form_id = t.tensor(ids, dtype=t.long)
        self._device: dict[t.device, t.Tensor] = {}

    def on(self, device: t.device) -> t.Tensor:
        if device not in self._device:
            self._device[device] = self.form_id.to(device)
        return self._device[device]

    def target_forms(self, word: str, candidate_ids) -> list[int]:
        """The forms of a hidden word: its own canonical form, if a token has it, and the forms of
        its candidate token ids."""
        forms = {int(self.form_id[int(i)]) for i in candidate_ids}
        if (own := self.index.get(canon(word))) is not None:
            forms.add(own)
        return sorted(forms)

    def rank(self, logits: t.Tensor, forms: list[int]) -> int:
        """The deduped rank of the hidden word whose forms are `forms`, from one row of logits."""
        form_id = self.on(logits.device)
        mine = t.isin(form_id, t.tensor(forms, device=logits.device))
        target = logits[mine].max()
        # The tokens of `forms` have logits <= target, so none of them is in `above`.
        above = form_id[logits > target]
        return int(t.unique(above).numel()) + 1

    def top(self, logits: t.Tensor, k: int) -> list[int]:
        """The token ids of the deduped top k: the ranking with only the first token of each form."""
        form_id = self.on(logits.device)
        n = min(logits.numel(), 64 * k)
        while True:
            values, ids = logits.topk(n)
            seen: set[int] = set()
            out = []
            for v, i, f in zip(
                values.tolist(), ids.tolist(), form_id[ids].tolist(), strict=True
            ):
                if v == float("-inf"):
                    return out
                if f not in seen:
                    seen.add(f)
                    out.append(i)
                    if len(out) == k:
                        return out
            if n == logits.numel():
                return out
            n = min(logits.numel(), n * 8)
