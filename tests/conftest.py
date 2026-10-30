import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


@pytest.fixture
def tokenizer():
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "Which",
        "city",
        "?",
        "Seoul",
        "is",
        "in",
        "Korea",
        ".",
        "Paris",
        "France",
        "Title",
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
    ]
    backend = Tokenizer(
        WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=256,
    )


@pytest.fixture
def example():
    return {
        "example_id": 0,
        "question": "Which city?",
        "title": "Title",
        "full_context": "Seoul is in Korea. Paris is in France.",
        "sentence_texts": ["Seoul is in Korea.", "Paris is in France."],
        "sentence_count": 2,
        "labels": [1, 0],
    }


@pytest.fixture
def tiny_model():
    from transformers import ModernBertConfig

    from model3 import TextProbNet

    config = ModernBertConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=256,
        local_attention=32,
        global_attn_every_n_layers=1,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        reference_compile=False,
    )
    return TextProbNet(
        model_name="offline-tiny-modernbert",
        model_variant="amortized",
        backbone_config=config.to_dict(),
        attn_implementation="sdpa",
    )
