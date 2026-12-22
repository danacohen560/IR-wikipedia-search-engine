"""Tokenisation shared by index building and query processing.

The regular expression and the stopword lists are the staff-provided ones from
Assignment 3 (GCP part). Index and query must go through the same function,
otherwise query words will not match the dictionary.
"""
import re
from functools import lru_cache

# nltk's current English stopword list (198 words), inlined so the server needs no download.
ENGLISH_STOPWORDS = frozenset("""i me my myself we our ours ourselves you you're
you've you'll you'd your yours yourself yourselves he him his himself she she's
her hers herself it it's its itself they them their theirs themselves what which
who whom this that that'll these those am is are was were be been being have has
had having do does did doing a an the and but if or because as until while of at
by for with about against between into through during before after above below to
from up down in out on off over under again further then once here there when
where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don don't should should've now d ll m o
re ve y he'd he'll he's i'd i'll i'm i've it'd it'll she'd she'll they'd they'll
they're they've we'd we'll we're we've ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't
hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn
needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn
wouldn't""".split())

CORPUS_STOPWORDS = frozenset("""category references also external links may first
see history people one two part thumb including second following many however
would became""".split())

STOPWORDS = ENGLISH_STOPWORDS | CORPUS_STOPWORDS

# Same matches as the staff regex; the group is non-capturing so that findall
# returns whole words.
RE_WORD = re.compile(r"[\#\@\w](?:['\-]?\w){2,24}", re.UNICODE)


def raw_tokens(text):
    """Lower-cased words, stopwords included."""
    return RE_WORD.findall(text.lower())


def tokenize(text):
    """Lower-cased words without stopwords, no stemming."""
    return [t for t in raw_tokens(text) if t not in STOPWORDS]


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem.porter import PorterStemmer
    return PorterStemmer()


def stem(token):
    return _stemmer().stem(token)
