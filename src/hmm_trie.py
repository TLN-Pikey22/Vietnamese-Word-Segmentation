"""Trie từ điển và HMM-Viterbi có điểm thưởng từ Trie (heuristic)."""
import math
import string


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False


class Trie:
    def __init__(self):
        self.root = TrieNode()
        self.size = 0

    def insert(self, word):
        node = self.root
        for syllable in word.split("_"):
            node = node.children.setdefault(syllable, TrieNode())
        if not node.is_end:
            self.size += 1
        node.is_end = True

    def search(self, word):
        node = self.root
        for syllable in word.split("_"):
            if syllable not in node.children:
                return False
            node = node.children[syllable]
        return node.is_end


def build_trie(words):
    trie = Trie()
    for word in words:
        trie.insert(word)
    return trie


def trie_matches(syllables, start, trie, max_len):
    node, matches = trie.root, []
    for index in range(start, min(start + max_len, len(syllables))):
        if syllables[index] not in node.children:
            break
        node = node.children[syllables[index]]
        if node.is_end:
            matches.append(index + 1)
    return matches


def get_trie_bonus(syllables, trie, max_len):
    """bonus[i] = số từ >= 2 tiếng trong Trie kết thúc ngay trước tiếng i."""
    bonus = [0] * (len(syllables) + 1)
    for start in range(len(syllables)):
        for end in trie_matches(syllables, start, trie, max_len):
            if end - start >= 2:
                bonus[end] += 1
    return bonus


def viterbi_trie(sentence, model, trie, max_len, weight=2):
    syllables = sentence.split()
    if not syllables:
        return ""
    states = model["states"]
    vocabulary = model["vocabulary"]
    start_prob = model["start_prob"]
    transition_prob = model["transition_prob"]
    emission_prob = model["emission_prob"]
    punctuation = set(string.punctuation)

    def emit(word):
        return word if word in vocabulary else "<UNK>"

    def process_segment(words):
        if not words:
            return ""
        n = len(words)
        dp = [{} for _ in range(n)]
        back = [{} for _ in range(n)]
        bonus = get_trie_bonus(words, trie, max_len)
        for state in states:
            dp[0][state] = (math.log(start_prob[state])
                            + math.log(emission_prob[state][emit(words[0])]))
        for i in range(1, n):
            for state in states:
                best, best_prev = float("-inf"), None
                for prev in states:
                    score = (dp[i - 1][prev]
                             + math.log(transition_prob[prev][state])
                             + math.log(emission_prob[state][emit(words[i])]))
                    if state == "B":
                        score += weight * bonus[i]
                    if score > best:
                        best, best_prev = score, prev
                dp[i][state] = best
                back[i][state] = best_prev
        last = max(dp[-1], key=dp[-1].get)
        path = [last]
        for i in range(n - 1, 0, -1):
            last = back[i][last]
            path.append(last)
        path.reverse()
        out = []
        for i, word in enumerate(words):
            if i > 0:
                out.append(" " if path[i] == "B" else "_")
            out.append(word)
        return "".join(out)

    result, segment = [], []
    for word in syllables:
        if all(ch in punctuation for ch in word):
            processed = process_segment(segment)
            if processed:
                result.append(processed)
            segment = []
            result.append(word)
        else:
            segment.append(word)
    processed = process_segment(segment)
    if processed:
        result.append(processed)
    return " ".join(result)
