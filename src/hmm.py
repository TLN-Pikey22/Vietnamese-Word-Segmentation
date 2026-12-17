
import math
import string
from collections import Counter, defaultdict


def train_hmm(train, alpha=1, min_count=2):
    states = ["B", "I"]

    start_counts = Counter()
    transition_counts = defaultdict(Counter)
    emission_counts = defaultdict(Counter)
    state_counts = Counter()
    syllable_counts = Counter()

    # Dem so lan xuat hien cua cac tieng
    for sentence in train["sentence"]:
        syllable_counts.update(sentence.split())

    # Chi giu cac tieng xuat hien tu min_count lan (None: giu tat ca)
    # min_count=None: giữ mọi tiếng đã gặp trong tập huấn luyện
    vocabulary = {
        syllable
        for syllable, count in syllable_counts.items()
        if min_count is None or count >= min_count
    }
    vocabulary.add("<UNK>")

    # Thong ke xac suat
    for sentence, segmented in zip(
        train["sentence"], train["segmented"]
    ):
        syllables = sentence.split()
        labels = []

        for word in segmented.split():
            parts = word.split("_")
            labels.extend(["B"] + ["I"] * (len(parts) - 1))

        if len(syllables) != len(labels):
            raise ValueError("So tieng va so nhan khong khop!")

        if not labels:
            continue

        start_counts[labels[0]] += 1

        for i, (syllable, state) in enumerate(
            zip(syllables, labels)
        ):
            if syllable not in vocabulary:
                syllable = "<UNK>"

            emission_counts[state][syllable] += 1
            state_counts[state] += 1

            if i > 0:
                transition_counts[labels[i - 1]][state] += 1

    start_prob = {}
    transition_prob = {}
    emission_prob = {}

    for state in states:
        start_prob[state] = (
            start_counts[state] + alpha
        ) / (
            sum(start_counts.values()) + alpha * len(states)
        )

    for previous_state in states:
        transition_prob[previous_state] = {}
        outgoing_total = sum(
            transition_counts[previous_state].values()
        )

        for state in states:
            transition_prob[previous_state][state] = (
                transition_counts[previous_state][state] + alpha
            ) / (
                outgoing_total + alpha * len(states)
            )

    for state in states:
        emission_prob[state] = {}

        for syllable in vocabulary:
            emission_prob[state][syllable] = (
                emission_counts[state][syllable] + alpha
            ) / (
                state_counts[state] + alpha * len(vocabulary)
            )

    return {
        "states": states,
        "vocabulary": vocabulary,
        "start_prob": start_prob,
        "transition_prob": transition_prob,
        "emission_prob": emission_prob
    }


def viterbi(sentence, model):
    syllables = sentence.split()

    if not syllables:
        return ""

    states = model["states"]
    vocabulary = model["vocabulary"]
    start_prob = model["start_prob"]
    transition_prob = model["transition_prob"]
    emission_prob = model["emission_prob"]
    punctuation = set(string.punctuation)

    result = []
    segment = []

    def process_segment(words):
        if not words:
            return ""

        n = len(words)
        dp = [{} for _ in range(n)]
        backpointer = [{} for _ in range(n)]

        first = words[0] if words[0] in vocabulary else "<UNK>"

        for state in states:
            dp[0][state] = (
                math.log(start_prob[state])
                + math.log(emission_prob[state][first])
            )

        for i in range(1, n):
            word = words[i] if words[i] in vocabulary else "<UNK>"

            for state in states:
                best_score = float("-inf")
                best_previous = None

                for previous_state in states:
                    score = (
                        dp[i - 1][previous_state]
                        + math.log(transition_prob[previous_state][state])
                        + math.log(emission_prob[state][word])
                    )

                    if score > best_score:
                        best_score = score
                        best_previous = previous_state

                dp[i][state] = best_score
                backpointer[i][state] = best_previous

        last_state = max(dp[-1], key=dp[-1].get)
        best_path = [last_state]

        for i in range(n - 1, 0, -1):
            last_state = backpointer[i][last_state]
            best_path.append(last_state)

        best_path.reverse()

        output = []

        for i, word in enumerate(words):
            if i > 0:
                output.append(
                    " " if best_path[i] == "B" else "_"
                )

            output.append(word)

        return "".join(output)

    for word in syllables:
        if all(char in punctuation for char in word):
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
