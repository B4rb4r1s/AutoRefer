"""
Candidate validation rules for keyword extraction

Filters out candidates that don't meet linguistic criteria for valid keywords.
"""
from typing import List, Tuple, Set
from dataclasses import dataclass, field
from ..kwe_types import Token, Candidate

from src.utils.logging import get_logger
logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of candidate validation"""
    is_valid: bool
    failed_rules: List[str] = field(default_factory=list)


# POS tags that cannot start a keyword phrase
INVALID_START_POS = {
    'ADP',    # prepositions: в, на, по, к, с
    'PART',   # particles: не, бы, же, ли
    'CCONJ',  # coordinating conjunctions: и, а, но
    'SCONJ',  # subordinating conjunctions: что, если, когда
    'PUNCT',  # punctuation
}

# POS tags that cannot end a keyword phrase (must end with noun-like)
VALID_END_POS = {
    'NOUN',   # common nouns
    'PROPN',  # proper nouns
}

# POS tags that cannot be single-word keywords
INVALID_SINGLE_WORD_POS = {
    'DET',    # determiners: этот, тот, какой
    'PRON',   # pronouns: он, она, это
    'ADP',    # prepositions
    'PART',   # particles
    'CCONJ',  # coordinating conjunctions
    'SCONJ',  # subordinating conjunctions
    'AUX',    # auxiliary verbs: быть, будет
    'INTJ',   # interjections
    'PUNCT',  # punctuation
    'X',      # unknown
}

# POS tags for service/functional words
SERVICE_POS = {
    'ADP', 'PART', 'CCONJ', 'SCONJ', 'DET', 'AUX', 'PUNCT'
}


class CandidateValidator:
    """
    Validates keyword candidates against linguistic rules.

    Rules:
    1. Cannot start with preposition (ADP) or particle (PART)
    2. Must end with NOUN or PROPN
    3. Tokens cannot be single-letter (unless abbreviation)
    4. Cannot consist only of stopwords
    5. Cannot be purely numeric
    6. Cannot have punctuation in the middle
    7. Single-word candidates must be NOUN/PROPN/ADJ
    8. No more than N consecutive stopwords
    """

    def __init__(
        self,
        min_token_length: int = 2,
        max_consecutive_stopwords: int = 2,
        allow_single_adj: bool = False,  # Allow single adjectives as keywords
    ):
        """
        Args:
            min_token_length: Minimum character length for tokens (except abbreviations)
            max_consecutive_stopwords: Maximum allowed consecutive stopwords
            allow_single_adj: Whether to allow single adjectives as keywords
        """
        self.min_token_length = min_token_length
        self.max_consecutive_stopwords = max_consecutive_stopwords
        self.allow_single_adj = allow_single_adj

    def validate(self, candidate: Candidate) -> ValidationResult:
        """
        Validate a single candidate against all rules.

        Args:
            candidate: Candidate to validate

        Returns:
            ValidationResult with validity status and failed rules
        """
        failed_rules = []

        # Rule 1: Cannot start with invalid POS
        if not self._check_start_pos(candidate):
            failed_rules.append("invalid_start_pos")

        # Rule 2: Must end with NOUN or PROPN
        if not self._check_end_pos(candidate):
            failed_rules.append("invalid_end_pos")

        # Rule 3: Token length check
        if not self._check_token_lengths(candidate):
            failed_rules.append("token_too_short")

        # Rule 4: Cannot consist only of stopwords
        if not self._check_not_all_stopwords(candidate):
            failed_rules.append("all_stopwords")

        # Rule 5: Cannot be purely numeric
        if not self._check_not_purely_numeric(candidate):
            failed_rules.append("purely_numeric")

        # Rule 6: No punctuation in the middle
        if not self._check_no_inner_punctuation(candidate):
            failed_rules.append("inner_punctuation")

        # Rule 7: Single-word POS check
        if not self._check_single_word_pos(candidate):
            failed_rules.append("invalid_single_word_pos")

        # Rule 8: Consecutive stopwords limit
        if not self._check_consecutive_stopwords(candidate):
            failed_rules.append("too_many_consecutive_stopwords")

        return ValidationResult(
            is_valid=len(failed_rules) == 0,
            failed_rules=failed_rules
        )

    def _check_start_pos(self, candidate: Candidate) -> bool:
        """Rule 1: Cannot start with preposition, particle, conjunction"""
        if not candidate.tokens:
            return False
        first_pos = candidate.tokens[0].pos
        return first_pos not in INVALID_START_POS

    def _check_end_pos(self, candidate: Candidate) -> bool:
        """Rule 2: Must end with NOUN or PROPN"""
        if not candidate.tokens:
            return False
        last_pos = candidate.tokens[-1].pos
        return last_pos in VALID_END_POS

    def _check_token_lengths(self, candidate: Candidate) -> bool:
        """Rule 3: Each token must have minimum length (unless abbreviation)"""
        for token in candidate.tokens:
            # Skip abbreviations - they can be short
            if token.is_abbr:
                continue
            # Skip if token has hyphen (compound words like "кое-что")
            if token.contains_hyphen:
                continue
            # Check length
            if len(token.text) < self.min_token_length:
                return False
        return True

    def _check_not_all_stopwords(self, candidate: Candidate) -> bool:
        """Rule 4: Cannot consist entirely of stopwords"""
        non_stopword_count = sum(1 for t in candidate.tokens if not t.is_stopword)
        return non_stopword_count > 0

    def _check_not_purely_numeric(self, candidate: Candidate) -> bool:
        """Rule 5: Cannot be only numbers"""
        # All tokens are NUM = invalid
        all_num = all(t.pos == 'NUM' for t in candidate.tokens)
        return not all_num

    def _check_no_inner_punctuation(self, candidate: Candidate) -> bool:
        """Rule 6: No punctuation tokens in the middle of phrase"""
        if len(candidate.tokens) <= 2:
            return True

        # Check middle tokens (not first and last)
        for token in candidate.tokens[1:-1]:
            if token.pos == 'PUNCT':
                return False
        return True

    def _check_single_word_pos(self, candidate: Candidate) -> bool:
        """Rule 7: Single-word keywords must have valid POS"""
        if candidate.length != 1:
            return True  # Only applies to single words

        pos = candidate.tokens[0].pos

        # Check against invalid single-word POS
        if pos in INVALID_SINGLE_WORD_POS:
            return False

        # If not allowing single adjectives, filter them
        if not self.allow_single_adj and pos == 'ADJ':
            return False

        return True

    def _check_consecutive_stopwords(self, candidate: Candidate) -> bool:
        """Rule 8: No more than N consecutive stopwords"""
        if candidate.length <= self.max_consecutive_stopwords:
            return True

        consecutive = 0
        max_consecutive = 0

        for token in candidate.tokens:
            if token.is_stopword:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0

        return max_consecutive <= self.max_consecutive_stopwords

    def filter_candidates(
        self,
        candidates: List[Candidate],
        return_stats: bool = False
    ) -> List[Candidate] | Tuple[List[Candidate], dict]:
        """
        Filter candidates by validation rules.

        Args:
            candidates: List of candidates to filter
            return_stats: If True, also return filtering statistics

        Returns:
            Filtered candidates (and optionally stats dict)
        """
        valid_candidates = []
        stats = {
            "total": len(candidates),
            "valid": 0,
            "filtered": 0,
            "by_rule": {}
        }

        for cand in candidates:
            result = self.validate(cand)

            if result.is_valid:
                valid_candidates.append(cand)
                stats["valid"] += 1
            else:
                stats["filtered"] += 1
                # Track which rules filtered candidates
                for rule in result.failed_rules:
                    stats["by_rule"][rule] = stats["by_rule"].get(rule, 0) + 1

        logger.info(
            f"Candidate validation: {stats['valid']}/{stats['total']} passed "
            f"({stats['filtered']} filtered)"
        )

        if stats["by_rule"]:
            logger.debug(f"Filtered by rule: {stats['by_rule']}")

        if return_stats:
            return valid_candidates, stats
        return valid_candidates


def create_default_validator() -> CandidateValidator:
    """Create validator with default settings for Russian scientific texts"""
    return CandidateValidator(
        min_token_length=2,
        max_consecutive_stopwords=2,
        allow_single_adj=False  # Single adjectives usually aren't good keywords
    )
