"""LIBERO instruction phrases for choosing the source and destination queries."""

_VERBS = {
    "put",
    "place",
    "pick",
    "take",
    "move",
    "grab",
    "select",
    "stack",
    "clean",
    "reorient",
    "get",
    "set",
    "bring",
    "drop",
    "throw",
    "remove",
    "hand",
    "push",
    "lift",
    "insert",
    "hang",
    "pour",
    "flip",
    "turn",
    "transfer",
    "sort",
    "store",
    "return",
    "leave",
    "arrange",
    "organize",
    "fetch",
    "collect",
    "gather",
    "pack",
    "load",
    "unload",
    "slide",
    "rotate",
    "fold",
    "wipe",
    "clear",
    "stand",
    "unstack",
    "make",
}


_PARTICLES = {"up", "down", "please", "away", "out", "sure", "there", "are", "is"}


_STOP = {
    "the",
    "a",
    "an",
    "all",
    "of",
    "some",
    "every",
    "each",
    "it",
    "them",
    "both",
    "any",
    "other",
    "this",
    "these",
    "those",
    "that",
    "its",
    "their",
    "more",
    "then",
    "or",
    "anywhere",
    "you",
    "me",
    "us",
}


_NUMBERS = {"one", "two", "three", "four", "five", "six", "1", "2", "3", "4", "5", "6"}


_OBJ_END = {
    "in",
    "into",
    "on",
    "onto",
    "to",
    "off",
    "out",
    "behind",
    "from",
    "away",
    "upright",
    "so",
    "that",
    "that's",
    "which",
    "with",
    "next",
    "near",
    "inside",
    "outside",
    "under",
    "over",
    "above",
    "below",
    "beside",
    "between",
    "at",
    "toward",
    "towards",
    "through",
    "around",
    "against",
    "back",
    "together",
    "upside",
    "are",
    "is",
}


_DEST_PREPS = {
    "in",
    "into",
    "on",
    "onto",
    "to",
    "behind",
    "inside",
    "outside",
    "under",
    "next",
    "near",
    "beside",
    "at",
    "over",
    "above",
    "below",
    "between",
    "atop",
    "toward",
    "towards",
    "against",
}


_DEST_END = {"and", "so", "then", "while", "without", "but"}


_RELATIONAL = {
    "front",
    "top",
    "center",
    "centre",
    "middle",
    "side",
    "edge",
    "corner",
    "left",
    "right",
    "bottom",
    "back",
}


def _content(w):
    return w not in _STOP and w.strip("()") not in _NUMBERS


def parse_phrases(words):
    """-> (object word indices, destination word indices) of a lower-cased instruction split into words."""
    n, i = len(words), 0
    while i < n and (words[i] in _VERBS or words[i] in _PARTICLES):
        i += 1
    obj, j = [], i
    while j < n:
        w = words[j]
        if w in _OBJ_END or (
            w == "and" and j + 1 < n and (words[j + 1] in _VERBS or words[j + 1] in {"do", "then"})
        ):
            break
        if _content(w) and w != "and":
            obj.append(j)
        j += 1
    for k in (p for p in range(n - 1, j - 1, -1) if words[p] in _DEST_PREPS):
        dest = []
        for p in range(k + 1, n):
            if words[p] in _DEST_END:
                break
            if _content(words[p]) and words[p] not in _DEST_PREPS:
                dest.append(p)
        if any(words[p] not in _RELATIONAL for p in dest):
            return obj, dest
    return obj, []


ADJECTIVES = {
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "pink",
    "purple",
    "white",
    "black",
    "brown",
    "gray",
    "grey",
    "silver",
    "gold",
    "golden",
    "beige",
    "tan",
    "dark",
    "light",
    "plastic",
    "metal",
    "metallic",
    "wooden",
    "wood",
    "ceramic",
    "glass",
    "paper",
    "cardboard",
    "rubber",
    "steel",
    "stainless",
    "aluminum",
    "silicone",
    "fabric",
    "leather",
    "big",
    "small",
    "large",
    "little",
    "tiny",
    "tall",
    "short",
    "long",
    "huge",
    "mini",
    "canned",
    "empty",
    "full",
    "dirty",
    "clean",
    "round",
    "square",
    "left",
    "right",
    "middle",
    "top",
    "bottom",
}
_PLACE_VERBS = {"pick", "put", "place"}


_PLACE_DROP = {"top", "front", "back", "bottom", "left", "right", "side", "middle", "center", "edge"}


def inside_object(instruction: str) -> list[str]:
    """Y's words of 'open the X and put|place the Y inside' (without articles); [] for any other instruction."""
    w = [x.strip(".,;:!?\"'") for x in (instruction or "").lower().split()]
    w = [x for x in w if x]
    if len(w) < 6 or w[0] != "open" or w[-1] != "inside" or "and" not in w:
        return []
    j = w.index("and")
    if j + 2 >= len(w) or w[j + 1] not in ("put", "place"):
        return []
    return [x for x in w[j + 2 : -1] if x not in ("the", "a", "an")]


def query_words(instruction):
    """Object and destination words used to form the two LIBERO attention queries."""
    words = [w.lower().strip(".,;:!?\"'") for w in instruction.split()]
    words = [w for w in words if w]
    obj, dest = parse_phrases(words)
    target = [words[i] for i in obj]
    inside = inside_object(instruction)
    if inside:
        container = [
            w
            for w in words[1 : words.index("and")]
            if w not in ("the", "a", "an") and w not in _PLACE_DROP and w not in ADJECTIVES
        ]
        return inside, container[-1:]
    destination = [words[i] for i in dest] if target and words[0] in _PLACE_VERBS else []
    names = [w for w in destination if w not in _PLACE_DROP and w not in ADJECTIVES]
    return target, names or destination[-1:]
