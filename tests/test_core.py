import json

import pytest
import torch
import torch.nn.functional as F

from amortized_data import (
    build_amortized_student_batch,
    build_teacher_variant_batch,
    find_sentence_spans,
    parse_label,
    tokenize_amortized_example,
)
from infer_m3 import build_doc_first_strategy
from loss_amortized import AmortizedSentenceImportanceLoss
from train_m3_amortized import build_parser, train
from utils import write_json


def test_paper_gate_and_threshold_have_no_rescue():
    strategy = build_doc_first_strategy()
    assert strategy.predict_critical_sentences({0: 100.0}, -100.0) == ["no"]
    assert strategy.predict_critical_sentences({0: 0.009}, 100.0) == ["no"]
    assert strategy.predict_critical_sentences({0: 0.01}, 100.0) == ["no"]
    assert strategy.predict_critical_sentences({0: 0.02}, 100.0) == ["yes"]
    assert strategy.predict_critical_sentences({0: -0.1}, 100.0) == ["no"]


def test_retention_cap_and_order():
    strategy = build_doc_first_strategy()
    labels = strategy.predict_critical_sentences(
        {0: 0.2, 1: 0.3, 2: 0.9, 3: 0.8, 4: 0.4}, 100.0
    )
    assert labels == ["no", "no", "yes", "yes", "no"]


@pytest.mark.parametrize("value", [-1, 0, 1, float("nan")])
def test_invalid_document_gate(value):
    with pytest.raises(ValueError):
        build_doc_first_strategy(t_doc=value)


def test_loss_matches_paper_and_stops_teacher_gradients():
    logits = torch.tensor([0.2], requires_grad=True)
    predictions = torch.tensor([[0.5, -0.1, 100.0]], requires_grad=True)
    teacher = torch.tensor([0.8, 0.3, 0.9], requires_grad=True)
    criterion = AmortizedSentenceImportanceLoss()
    result = criterion(
        logits,
        predictions,
        torch.tensor([[True, True, False]]),
        torch.tensor([[1, 0, -100]]),
        torch.tensor([1.0]),
        torch.tensor([0]),
        teacher,
        torch.tensor([0, 0, 0]),
        torch.tensor([0, 1, 2]),
    )
    expected = (
        F.smooth_l1_loss(predictions[0, :2], torch.tensor([0.5, -0.1]))
        + 1.5 * torch.relu(torch.tensor(0.35) - (predictions[0, 0] - predictions[0, 1]))
        + F.smooth_l1_loss(predictions[0, 1:2], torch.zeros(1))
        + 0.6
        * F.binary_cross_entropy_with_logits(
            logits, torch.ones(1), pos_weight=torch.tensor([5.0])
        )
    )
    torch.testing.assert_close(result, expected)
    result.backward()
    assert teacher.grad is None
    assert predictions.grad[0, 2] == 0
    assert logits.grad is not None


def test_teacher_targets_are_signed_and_grouped():
    targets, mask = AmortizedSentenceImportanceLoss()._build_teacher_targets(
        4,
        torch.zeros(2),
        torch.tensor([9.0, 1.0, 1.5, 0.2]),
        torch.tensor([7, 4, 4, 4]),
        torch.tensor([0, 0, 1, 2]),
    )
    torch.testing.assert_close(targets, torch.tensor([-0.5, 0.8]))
    assert mask.all()


def test_single_sentence_redaction_is_empty(tokenizer, example):
    example.update(
        full_context="Seoul.",
        sentence_texts=["Seoul."],
        sentence_count=1,
        labels=[1],
        title="",
    )
    batch = build_teacher_variant_batch([example], tokenizer, 64)
    assert batch["teacher_context_indices"].tolist() == [0, 1]
    assert (
        tokenizer.decode(batch["teacher_input_ids"][1], skip_special_tokens=True)
        == "Which city ?"
    )


def test_masks_exclude_title_query_and_padding(tokenizer, example):
    batch = build_amortized_student_batch([example], tokenizer, 64)
    mask = batch["sentence_token_mask"][0]
    text = tokenizer.decode(batch["input_ids"][0][mask[0]], skip_special_tokens=True)
    assert text == "Seoul is in Korea ."
    assert not (mask & ~batch["attention_mask"][0].bool()).any()
    assert not (mask[0] & mask[1]).any()


def test_partial_sentence_is_unscored(tokenizer):
    encoded = tokenize_amortized_example(
        "Which city?",
        "Seoul is in Korea. Paris is in France.",
        ["Seoul is in Korea.", "Paris is in France."],
        tokenizer,
        13,
    )
    assert encoded["sentence_token_mask"][0].any()
    assert not encoded["sentence_token_mask"][1].any()


def test_repeated_sentence_alignment_and_missing_span():
    assert find_sentence_spans("Seoul. Seoul.", ["Seoul.", "Seoul."]) == [
        (0, 6),
        (7, 13),
    ]
    with pytest.raises(ValueError):
        find_sentence_spans("Seoul.", ["Seoul.", "Seoul."])


@pytest.mark.parametrize("value", ["maybe", None, 2, "not yes"])
def test_invalid_labels_fail(value):
    with pytest.raises(ValueError):
        parse_label(value)


def test_model_single_encoding_and_offline_roundtrip(
    tiny_model, tokenizer, example, tmp_path
):
    batch = build_amortized_student_batch([example], tokenizer, 64)
    calls = []
    handle = tiny_model.bert.register_forward_hook(lambda *args: calls.append(1))
    tiny_model.eval()
    with torch.no_grad():
        expected = tiny_model(
            batch["input_ids"], batch["attention_mask"], batch["sentence_token_mask"]
        )
    handle.remove()
    assert len(calls) == 1
    tiny_model.save_pretrained(tmp_path)
    from model3 import TextProbNet

    loaded = TextProbNet.from_pretrained(tmp_path, attn_implementation="sdpa").eval()
    with torch.no_grad():
        actual = loaded(
            batch["input_ids"], batch["attention_mask"], batch["sentence_token_mask"]
        )
    torch.testing.assert_close(actual["sentence_deltas"], expected["sentence_deltas"])
    # A partially corrupted export must not pass with a randomly initialized head.
    state = torch.load(tmp_path / "pytorch_model.bin", weights_only=True)
    del state["sentence_delta_head.output.weight"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(RuntimeError, match="Missing key"):
        TextProbNet.from_pretrained(tmp_path, attn_implementation="sdpa")


def test_teacher_forward_has_no_grad_and_restores_mode(tiny_model, tokenizer, example):
    from train_m3_amortized import run_teacher_forward

    batch = build_teacher_variant_batch([example], tokenizer, 64)
    tiny_model.train()
    scores = run_teacher_forward(tiny_model, batch, torch.device("cpu"), batch_size=1)
    assert scores.shape == (3,)
    assert not scores.requires_grad
    assert tiny_model.training


def test_clue_free_loss_anchors_all_sentences():
    criterion = AmortizedSentenceImportanceLoss()
    deltas = torch.tensor([[0.5, -0.2]], requires_grad=True)
    logits = torch.tensor([-0.3], requires_grad=True)
    teacher = torch.tensor([0.0, 0.0, 0.0])
    value = criterion(
        logits,
        deltas,
        torch.ones(1, 2, dtype=torch.bool),
        torch.zeros(1, 2, dtype=torch.long),
        torch.zeros(1),
        torch.tensor([0]),
        teacher,
        torch.zeros(3, dtype=torch.long),
        torch.arange(3),
    )
    expected = 2 * F.smooth_l1_loss(
        deltas, torch.zeros_like(deltas)
    ) + 0.6 * F.binary_cross_entropy_with_logits(logits, torch.zeros(1))
    torch.testing.assert_close(value, expected)
    value.backward()
    assert torch.isfinite(deltas.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is optional")
def test_cuda_mixed_precision_training_path(tiny_model, tokenizer, example):
    from amortized_data import collate_fn_amortized_sent_imp
    from train_m3_amortized import compute_amortized_loss

    model = tiny_model.to("cuda").train()
    batch = collate_fn_amortized_sent_imp([example], tokenizer, 64)
    loss = compute_amortized_loss(
        model,
        batch,
        AmortizedSentenceImportanceLoss(),
        torch.device("cuda"),
        torch.bfloat16,
        2,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_appendix_defaults_are_explicit():
    defaults = vars(build_parser().parse_args(["train.json"]))
    expected = {
        "objective": "marginal",
        "augmentation": False,
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "num_pooling_heads": 8,
        "per_device_batch_size": 16,
        "gradient_accumulation_steps": 8,
        "lr": 7e-5,
        "weight_decay": 0.02,
        "warmup_steps": 200,
        "num_epochs": 6,
        "rank_margin": 0.35,
        "distill_weight": 1.0,
        "rank_weight": 1.5,
        "zero_anchor_weight": 1.0,
        "bce_weight": 0.6,
        "doc_pos_weight": 5.0,
    }
    for name, value in expected.items():
        assert defaults[name] == value, name


@pytest.mark.parametrize("objective", ["marginal", "binary"])
def test_real_modernbert_lora_train_export_reload(
    tmp_path, tiny_model, tokenizer, example, objective, monkeypatch
):
    source = tmp_path / "backbone"
    tiny_model.bert.save_pretrained(source)
    tokenizer.save_pretrained(source)

    def record(index):
        return {
            "question": f"Which city {index}?",
            "full_context": example["full_context"],
            "sentences": [
                {"sentence": sentence, "label": label}
                for sentence, label in zip(example["sentence_texts"], ["yes", "no"])
            ],
        }

    train_path, val_path = tmp_path / "train.json", tmp_path / "val.json"
    write_json(train_path, [record(i) for i in range(5)])
    write_json(val_path, [record(i) for i in range(5, 7)])
    destination = tmp_path / "run"
    args = build_parser().parse_args(
        [
            str(train_path),
            "--objective",
            objective,
            "--validation_data",
            str(val_path),
            "--saved_models",
            str(destination),
            "--model_name",
            str(source),
            "--num_epochs",
            "2",
            "--per_device_batch_size",
            "2",
            "--gradient_accumulation_steps",
            "2",
            "--warmup_steps",
            "0",
            "--teacher_batch_size",
            "2",
            "--max_seq_length",
            "64",
            "--lora_r",
            "4",
            "--device",
            "cpu",
            "--no-augmentation",
        ]
    )
    if objective == "binary":

        def unexpected_teacher(*args, **kwargs):
            raise AssertionError("The BCE ablation must not compute counterfactuals")

        monkeypatch.setattr(
            "train_m3_amortized.run_teacher_forward", unexpected_teacher
        )
    train(args)
    ranking = json.loads((destination / "checkpoint_ranking.json").read_text())
    assert len(ranking) == 2
    assert ranking[0]["validation_loss"] <= ranking[1]["validation_loss"]
    manifest = json.loads((destination / "run_manifest.json").read_text())
    assert not set(manifest["train_questions"]) & set(manifest["validation_questions"])
    assert manifest["training_seconds"] > 0
    import spacy

    from compress import QueryAwareCompressor

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    compressor = QueryAwareCompressor.from_pretrained(
        ranking[0]["path"], device="cpu", spacy=nlp
    )
    assert compressor.model.model_variant == "amortized"
    assert compressor.model.training_objective == objective
    # Compare the unmerged PEFT snapshot with the exported inference model.
    from train_m3_amortized import build_training_model

    peft_model = build_training_model(args, tiny_model.backbone_config)
    snapshot = torch.load(ranking[0]["snapshot"], weights_only=True, map_location="cpu")
    peft_model.load_state_dict(snapshot["model"], strict=True)
    peft_model.eval()
    inputs = build_amortized_student_batch([example], tokenizer, 64)
    with torch.inference_mode():
        expected = peft_model(
            inputs["input_ids"], inputs["attention_mask"], inputs["sentence_token_mask"]
        )
        actual = compressor.model(
            inputs["input_ids"], inputs["attention_mask"], inputs["sentence_token_mask"]
        )
    for name in ["chunk_logits", "sentence_deltas"]:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-5, rtol=1e-4)
    assert compressor.settings()["max_keep_ratio"] == (
        1.0 if objective == "binary" else 0.4
    )
    results = compressor.compress(
        [("Which city?", [{"text": example["full_context"]}])]
    )
    assert len(results[0]) == 1
    assert not any("lora_" in key for key in compressor.model.state_dict())


def test_augmentation_is_shared_by_student_and_counterfactuals(
    tokenizer, example, monkeypatch
):
    from amortized_data import (
        augment_example,
        build_title_context_text,
        collate_fn_amortized_sent_imp,
        remove_sentence_from_context,
    )

    monkeypatch.setattr("amortized_data.random.random", lambda: 0.0)
    monkeypatch.setattr("amortized_data.random.choice", lambda values: values[0])
    original = {
        **example,
        "full_context": "Seoul is in Korea. Paris is in France. Seoul.",
        "sentence_texts": ["Seoul is in Korea.", "Paris is in France.", "Seoul."],
        "sentence_count": 3,
        "labels": [1, 0, 0],
    }
    augmented = augment_example(original)
    batch = collate_fn_amortized_sent_imp([original], tokenizer, 128, augment=True)
    expected = build_amortized_student_batch([augmented], tokenizer, 128)
    assert torch.equal(batch["input_ids"], expected["input_ids"])
    assert batch["sentence_labels"].tolist() == [[1, 0]]
    # Full and deleted variants retain identical boundary phrases and nuisance deletions.
    spans = find_sentence_spans(augmented["full_context"], augmented["sentence_texts"])
    for row, context_index in enumerate(batch["teacher_context_indices"]):
        context = (
            augmented["full_context"]
            if context_index == 0
            else remove_sentence_from_context(
                augmented["full_context"],
                augmented["sentence_texts"][context_index - 1],
                spans[context_index - 1],
            )
        )
        tokens = tokenizer(
            augmented["question"],
            build_title_context_text(augmented["title"], context, tokenizer)[0],
        )
        actual = batch["teacher_input_ids"][row][
            batch["teacher_attention_mask"][row].bool()
        ].tolist()
        assert actual == tokens["input_ids"]
    assert original["labels"] == [1, 0, 0]  # dataset records are not mutated


def test_incomplete_teacher_supervision_is_an_error():
    criterion = AmortizedSentenceImportanceLoss()
    with pytest.raises(ValueError, match="Missing leave-one-out"):
        criterion(
            torch.zeros(1),
            torch.zeros(1, 2),
            torch.ones(1, 2, dtype=torch.bool),
            torch.tensor([[1, 0]]),
            torch.ones(1),
            torch.tensor([0]),
            torch.tensor([0.0, 0.0]),
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
        )
    with pytest.raises(ValueError, match="Duplicate counterfactual"):
        criterion._build_teacher_targets(
            0,
            torch.zeros(2),
            torch.zeros(3),
            torch.zeros(3, dtype=torch.long),
            torch.tensor([0, 1, 1]),
        )


def test_training_rejects_truncated_evidence(tiny_model, tokenizer, example):
    from amortized_data import collate_fn_amortized_sent_imp
    from train_m3_amortized import compute_amortized_loss

    batch = collate_fn_amortized_sent_imp([example], tokenizer, 13)
    with pytest.raises(ValueError, match="truncated"):
        compute_amortized_loss(
            tiny_model, batch, AmortizedSentenceImportanceLoss(), torch.device("cpu")
        )


def test_question_disjoint_split_and_original_support_indices():
    from prepare_data.prepare_data_uni import prepare_hotpot
    from utils import split_by_question

    raw = [
        {
            "question": f"Question {i}",
            "_id": str(i),
            "context": [["Title", ["", "Seoul."]], ["Other", ["Paris."]]],
            "supporting_facts": [["Title", 1]],
        }
        for i in range(20)
    ]
    grouped = prepare_hotpot(raw, 0.3, 42)
    assert len(grouped) == 6
    assert all(row["sentences"][0]["label"] == "yes" for row in grouped)
    train_rows, validation = split_by_question(grouped)
    assert not {row["question"] for row in train_rows} & {
        row["question"] for row in validation
    }
    assert grouped == prepare_hotpot(list(reversed(raw)), 0.3, 42)


def test_eval_counts_unseen_critical_sentences_as_missed():
    from eval_bert_m3 import evaluate_scored

    result = evaluate_scored(
        [
            {
                "labels": [1, 1],
                "scores": [1.0, 0.0],
                "visible": [True, False],
                "chunk_logit": 10.0,
            }
        ],
        build_doc_first_strategy(max_keep_ratio=1.0),
    )
    assert result["critical_recall"] == 0.5
    assert result["unscored_critical_sentences"] == 1


def test_gradient_checkpointing_preserves_lora_gradients(
    tmp_path, tiny_model, tokenizer, example
):
    from amortized_data import collate_fn_amortized_sent_imp
    from train_m3_amortized import build_training_model, compute_amortized_loss

    source = tmp_path / "backbone"
    tiny_model.bert.save_pretrained(source)
    args = build_parser().parse_args(
        [
            "unused.json",
            "--model_name",
            str(source),
            "--gradient_checkpointing",
            "--lora_r",
            "4",
        ]
    )
    model = build_training_model(args).train()
    batch = collate_fn_amortized_sent_imp([example], tokenizer, 64)
    compute_amortized_loss(
        model, batch, AmortizedSentenceImportanceLoss(), torch.device("cpu")
    ).backward()
    gradients = [p.grad for name, p in model.named_parameters() if "lora_" in name]
    assert any(g is not None and torch.count_nonzero(g) > 0 for g in gradients)
    assert all(
        not p.requires_grad
        for name, p in model.bert.named_parameters()
        if "lora_" not in name
    )


def test_uneven_microbatches_match_one_full_batch_update(
    tmp_path, tiny_model, tokenizer, example
):
    source = tmp_path / "backbone"
    tiny_model.bert.save_pretrained(source)
    tokenizer.save_pretrained(source)
    records = [
        {
            "question": f"Query {i}",
            "full_context": example["full_context"],
            "sentences": [
                {"sentence": text, "label": "yes" if i % 2 and j == 0 else "no"}
                for j, text in enumerate(example["sentence_texts"])
            ],
        }
        for i in range(6)
    ]
    train_path, val_path = tmp_path / "train.json", tmp_path / "validation.json"
    write_json(train_path, records[:5])
    write_json(val_path, records[5:])
    paths = []
    for size, accumulation in [(5, 1), (2, 3)]:
        output = tmp_path / f"run-{size}"
        args = build_parser().parse_args(
            [
                str(train_path),
                "--validation_data",
                str(val_path),
                "--saved_models",
                str(output),
                "--model_name",
                str(source),
                "--num_epochs",
                "1",
                "--per_device_batch_size",
                str(size),
                "--gradient_accumulation_steps",
                str(accumulation),
                "--warmup_steps",
                "0",
                "--max_seq_length",
                "64",
                "--lora_r",
                "4",
                "--dropout_rate",
                "0",
                "--lora_dropout",
                "0",
                "--device",
                "cpu",
            ]
        )
        train(args)
        paths.append(output / "epoch_1.pt")
    states = [
        torch.load(path, weights_only=True, map_location="cpu")["model"]
        for path in paths
    ]
    for name in states[0]:
        torch.testing.assert_close(
            states[0][name], states[1][name], rtol=1e-4, atol=1e-5, msg=name
        )


def test_shared_export_preserves_order_and_consistent_token_counts(tokenizer):
    import spacy

    from compress import QueryAwareCompressor
    from compress2json import compress_contexts_batch
    from utils import count_tokens

    class Scorer(torch.nn.Module):
        model_variant = "amortized"
        training_objective = "marginal"

        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, input_ids, attention_mask, sentence_token_mask):
            self.batch_sizes.append(len(input_ids))
            return {
                "chunk_logits": torch.ones(len(input_ids)),
                "sentence_deltas": torch.ones(sentence_token_mask.shape[:2]),
                "sentence_valid_mask": sentence_token_mask.any(-1),
            }

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    model = Scorer()
    compressor = QueryAwareCompressor(
        model, tokenizer, device="cpu", spacy=nlp, max_keep_ratio=1.0
    )
    paragraphs = [
        {"title": str(i), "text": "Seoul is in Korea.", "id": i} for i in range(5)
    ]
    results = compressor.compress([("Which city?", paragraphs)], infer_bs=2)
    assert model.batch_sizes == [2, 2, 1]
    assert [p["id"] for p in results[0]] == list(range(5))
    records = [{"question": "Which city?", "answers": ["Seoul"], "ctxs": paragraphs}]
    exported, metadata = compress_contexts_batch(records, 5, 2, compressor)
    assert exported[0]["answers"] == ["Seoul"]
    assert metadata["compression_ratio"] == 1.0
    assert metadata["compressed_tokens"] == count_tokens(
        exported[0]["compressed_document"]
    )
    assert exported[0]["compressed_document"].startswith("0; 1; 2; 3; 4:")


def test_preparation_cli_and_evaluation_cache(tmp_path, monkeypatch):
    import sys

    from eval_bert_m3 import main as evaluate
    from prepare_data.prepare_data_uni import main as prepare
    from utils import read_records

    source, destination = tmp_path / "hotpot.json", tmp_path / "prepared"
    write_json(
        source,
        [
            {
                "question": f"Question {i}",
                "_id": str(i),
                "context": [["Title", ["Seoul."]]],
                "supporting_facts": [["Title", 0]],
            }
            for i in range(20)
        ],
    )
    monkeypatch.setattr(
        sys, "argv", ["prepare_data_uni.py", str(source), str(destination)]
    )
    prepare()
    train_rows, validation = (
        read_records(destination / "train.json"),
        read_records(destination / "validation.json"),
    )
    assert not {row["question"] for row in train_rows} & {
        row["question"] for row in validation
    }
    cache, report = tmp_path / "scores.json", tmp_path / "thresholds.json"
    write_json(
        cache,
        {
            "objective": "marginal",
            "data": [
                {
                    "question": "Question",
                    "labels": [1, 0],
                    "chunk_logit": 2.0,
                    "scores": [0.8, -0.1],
                    "visible": [True, True],
                }
            ],
        },
    )
    evaluate(
        [
            "--scores_in",
            str(cache),
            "--output",
            str(report),
            "--t_doc_min",
            ".1",
            "--t_doc_max",
            ".12",
        ]
    )
    assert len(json.loads(report.read_text())["data"]) == 3


def test_reader_only_mode_reuses_end2end(tmp_path, monkeypatch):
    import sys

    import end2end
    from utils import evaluate_batch as score_batch

    class ReaderOnly:
        cuda_visible_devices = None
        compressor = None

        def __init__(self, **settings):
            assert settings["use_raw"]

        def process_batch(
            self, questions, segments, references, compressed_documents=None
        ):
            assert segments == [[]]
            assert compressed_documents == ["Seoul."]
            return (
                ["Seoul"],
                references,
                {
                    "compress_time_per_question": 0.0,
                    "generate_time_per_question": 0.01,
                    "total_inference_time_per_question": 0.01,
                    "original_tokens": 2,
                    "compressed_tokens": 2,
                    "empty_prediction_count": 0,
                },
            )

        evaluate_batch = staticmethod(score_batch)

    source, destination = tmp_path / "compressed.json", tmp_path / "answers.json"
    write_json(
        source,
        {
            "data": [
                {
                    "question": "Which city?",
                    "answers": ["Seoul"],
                    "compressed_document": "Seoul.",
                }
            ]
        },
    )
    monkeypatch.setattr(end2end, "EndToEndPipeline", ReaderOnly)
    monkeypatch.setattr(end2end, "reset_cuda_peak_vram_stats", lambda: None)
    monkeypatch.setattr(end2end, "print_peak_vram_usage", lambda devices: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "end2end.py",
            "-i",
            str(source),
            "--precompressed",
            "--output",
            str(destination),
        ],
    )
    end2end.main()
    result = json.loads(destination.read_text())
    assert result["quality"]["exact_match_percentage"] == 100.0
    assert result["data"][0]["prediction"] == "Seoul"
    assert result["metadata"]["compression_ratio"] is None
    assert result["metadata"]["compress_seconds_per_question"] is None


def test_failed_reader_is_not_counted_as_an_empty_prediction(monkeypatch):
    from utils import generate_answers_api

    monkeypatch.setattr(
        "prepare_data.ask_vertex.ask_vertex", lambda *args, **kwargs: None
    )
    with pytest.raises(RuntimeError, match="Reader API failed"):
        generate_answers_api(["test prompt"], "fake model")


def test_sweep_default_protocol_has_three_runs():
    from run_end2end_sweep import build_parser

    args = build_parser().parse_args([])
    assert args.batch_sizes == [8, 16, 32]
    assert args.gpu_ids == ["0"]


def test_sweep_preserves_checkpoint_selector_settings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import run_end2end_sweep as sweep

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sweep.subprocess, "run", run)
    monkeypatch.setattr(
        sweep,
        "parse_log_metrics",
        lambda path: ({key: 1 for key in sweep.REQUIRED_METRIC_KEYS}, True, []),
    )
    checkpoint = tmp_path / "binary"
    checkpoint.mkdir()
    write_json(
        checkpoint / "binary_config.json",
        {"sentence_threshold": 0.3, "max_keep_ratio": 1.0},
    )
    result = sweep.run_end2end_once(
        checkpoint,
        "toy",
        tmp_path / "input.json",
        8,
        "0",
        "python",
        tmp_path / "end2end.py",
        tmp_path / "run.log",
    )
    assert result["status"] == "success"
    assert not {
        "--t_doc",
        "--min_delta",
        "--max_keep_ratio",
        "--sentence_threshold",
    } & set(commands[0])
    assert "max_keep_ratio" not in result
    payload = sweep.build_checkpoint_payload(
        checkpoint,
        tmp_path,
        "binary",
        tmp_path / "output.json",
        [],
        [8, 16, 32],
        "0",
        "python",
        tmp_path / "end2end.py",
    )
    assert payload["checkpoint"]["binary_config"]["max_keep_ratio"] == 1.0


def test_redaction_preserves_text_outside_the_requested_span():
    from amortized_data import remove_sentence_from_context

    passage = "Seoul.\n\nParis.\n\nSeoul."
    sentences = ["Seoul.", "Paris.", "Seoul."]
    spans = find_sentence_spans(passage, sentences)
    assert (
        remove_sentence_from_context(passage, sentences[1], spans[1])
        == "Seoul.\n\n\n\nSeoul."
    )
    assert (
        remove_sentence_from_context(passage, sentences[2], spans[2])
        == "Seoul.\n\nParis.\n\n"
    )
    with pytest.raises(ValueError, match="does not match"):
        remove_sentence_from_context(passage, "Paris.", spans[0])


def test_precompressed_reader_preserves_exact_prompt():
    from end2end import EndToEndPipeline
    from utils import format_prompt

    pipeline = EndToEndPipeline.__new__(EndToEndPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.use_raw = True
    pipeline.use_api = True
    pipeline.reader_tokenizer = None
    captured = []
    pipeline.generate_answers = lambda prompts: captured.extend(prompts) or ["Seoul"]
    document = "Seoul: Seoul is in Korea.\n\nParis: Paris is in France."
    predictions, _, metrics = pipeline.process_batch(
        ["Which city?"], [[]], [["Seoul"]], compressed_documents=[document]
    )
    assert predictions == ["Seoul"]
    assert captured == [format_prompt("Which city?", document, use_api=True)]
    assert metrics["original_tokens"] == 0  # unknown in a reader-only run


def test_runners_share_one_strict_cached_segmenter(monkeypatch, tiny_model, tokenizer):
    import spacy

    import utils
    from compress import QueryAwareCompressor
    from end2end import EndToEndPipeline, preprocess_single_question

    calls = []
    pipeline = spacy.blank("en")
    pipeline.add_pipe("sentencizer")

    def load(name, **kwargs):
        calls.append(name)
        return pipeline

    monkeypatch.setattr(utils, "nlp", None)
    monkeypatch.setattr(utils.spacy, "load", load)
    compressor = QueryAwareCompressor(tiny_model, tokenizer, device="cpu")
    reader = EndToEndPipeline.__new__(EndToEndPipeline)
    reader.k = 20
    row = {"ctxs": [{"text": "Seoul.", "title": "Title"}]}
    assert reader.preprocess_contexts(row) == preprocess_single_question((row, 20))
    assert compressor.nlp is pipeline
    assert calls == ["en_core_web_sm"]
    monkeypatch.setattr(utils, "nlp", None)
    monkeypatch.setattr(
        utils.spacy, "load", lambda *a, **kw: (_ for _ in ()).throw(OSError("missing"))
    )
    with pytest.raises(OSError, match="Install the selected spaCy pipeline"):
        utils.get_nlp()


def test_legacy_binary_settings_and_explicit_override(tmp_path, tiny_model, tokenizer):
    import spacy

    from compress import QueryAwareCompressor

    tiny_model.training_objective = "binary"
    tiny_model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    write_json(
        tmp_path / "binary_config.json",
        {
            "baseline_type": "binary_sentence_classifier",
            "sentence_logit_field": "sentence_deltas",
            "training_loss": "binary_sentence_bce",
            "sentence_threshold": 0.3,
            "max_keep_ratio": 1.0,
            "min_keep": 0,
        },
    )
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    compressor = QueryAwareCompressor.from_pretrained(tmp_path, device="cpu", spacy=nlp)
    assert compressor.settings()["sentence_threshold"] == 0.3
    assert compressor.settings()["max_keep_ratio"] == 1.0
    assert (
        compressor.inference_strategy.predict_critical_sentences(
            {0: 0.0, 1: 0.0, 2: 0.0}
        )
        == ["yes"] * 3
    )
    override = QueryAwareCompressor.from_pretrained(
        tmp_path, device="cpu", spacy=nlp, sentence_threshold=0.8
    )
    assert override.inference_strategy.predict_critical_sentences({0: 0.0}) == ["no"]
    from infer_m3 import BinaryThresholdStrategy

    assert BinaryThresholdStrategy(0.8, min_keep=1).predict_critical_sentences(
        {0: 0.0}
    ) == ["yes"]


def test_teacher_microbatch_outputs_match(tiny_model, tokenizer, example):
    from train_m3_amortized import run_teacher_forward

    variants = build_teacher_variant_batch([example], tokenizer, 64)
    device = torch.device("cpu")
    single = run_teacher_forward(tiny_model, variants, device, batch_size=1)
    full = run_teacher_forward(tiny_model, variants, device, batch_size=3)
    torch.testing.assert_close(single, full, atol=1e-6, rtol=1e-5)
    assert not single.requires_grad
    assert tiny_model.training


def test_scalar_scores_retain_fp32_under_autocast(tiny_model, tokenizer, example):
    tiny_model.eval()
    with torch.no_grad():
        tiny_model.final_classifier.weight.zero_()
        tiny_model.final_classifier.bias.fill_(2.001)
        tiny_model.sentence_delta_head.output.weight.zero_()
        tiny_model.sentence_delta_head.output.bias.fill_(0.01001)
    inputs = build_amortized_student_batch([example], tokenizer, 64)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        result = tiny_model(
            inputs["input_ids"], inputs["attention_mask"], inputs["sentence_token_mask"]
        )
    for key, value in [("chunk_logits", 2.001), ("sentence_deltas", 0.01001)]:
        scores = result[key]
        assert scores.dtype == torch.float32
        torch.testing.assert_close(
            scores, torch.full_like(scores, value), atol=1e-7, rtol=0
        )
        assert not torch.equal(scores, scores.bfloat16().float())


def test_noop_augmentation_preserves_document_boundaries(example, monkeypatch):
    from amortized_data import augment_example

    original = {**example, "full_context": "Seoul is in Korea.\n\nParis is in France."}
    monkeypatch.setattr("amortized_data.random.random", lambda: 1.0)
    assert augment_example(original)["full_context"] == original["full_context"]


def test_preparation_uses_inference_document_separator():
    import spacy

    from prepare_data.prepare_data_uni import prepare_hotpot
    from utils import preprocess_contexts

    sentences = ["Seoul is in Korea.", "Paris is in France."]
    row = {
        "question": "Which city?",
        "context": [["A", [sentences[0]]], ["B", [sentences[1]]]],
        "supporting_facts": [["A", 0]],
    }
    prepared = prepare_hotpot([row], fraction=1.0)[0]
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    retrieved = preprocess_contexts(
        {"ctxs": [{"title": t, "text": s} for t, s in zip(["A", "B"], sentences)]},
        20,
        nlp,
    )
    assert prepared["full_context"] == retrieved[0]["text"] == "\n".join(sentences)


def test_cached_modernbert_tokenizer_masks(example):
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-large", use_fast=True, local_files_only=True
        )
    except OSError:
        pytest.skip("ModernBERT tokenizer is not cached locally")
    tokenized = tokenize_amortized_example(
        example["question"],
        example["full_context"],
        example["sentence_texts"],
        tokenizer,
        max_length=128,
        title=example["title"],
    )
    assert tokenized["sentence_token_mask"].any(dim=1).all()
    from amortized_data import build_title_context_text

    context, offset = build_title_context_text(
        example["title"], example["full_context"], tokenizer
    )
    encoding = tokenizer(example["question"], context, return_offsets_mapping=True)
    for i, mask in enumerate(tokenized["sentence_token_mask"]):
        start, end = tokenized["sentence_spans"][i]
        for index in mask.nonzero().flatten().tolist():
            left, right = encoding["offset_mapping"][index]
            assert encoding.sequence_ids()[index] == 1
            assert right > start + offset and left < end + offset


@pytest.mark.parametrize("failure", [None, "backend", "checkpoint"])
def test_inference_backend_fallback_does_not_hide_bad_weights(monkeypatch, failure):
    import model3

    calls = []

    class Loaded:
        def to(self, device):
            return self

        def eval(self):
            return self

    def load(cls, path, **options):
        calls.append(options)
        if options["attn_implementation"] == "flash_attention_2":
            if failure == "backend":
                raise RuntimeError("Failed to load AutoModel: incompatible FA2")
            if failure == "checkpoint":
                raise RuntimeError("Missing key in state_dict")
        return Loaded()

    monkeypatch.setattr(model3.TextProbNet, "from_pretrained", classmethod(load))
    monkeypatch.setattr(model3, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    if failure == "checkpoint":
        with pytest.raises(RuntimeError, match="Missing key"):
            model3.TextProbNet.load_for_inference("test", "cuda")
        assert len(calls) == 1
    elif failure == "backend":
        with pytest.warns(UserWarning, match="FA2 initialization failed"):
            model3.TextProbNet.load_for_inference("test", "cuda")
        assert [call["attn_implementation"] for call in calls] == [
            "flash_attention_2",
            "sdpa",
        ]
    else:
        model3.TextProbNet.load_for_inference("test", "cuda")
        assert calls == [
            {"attn_implementation": "flash_attention_2", "torch_dtype": torch.bfloat16}
        ]
        calls.clear()
        model3.TextProbNet.load_for_inference("test", "cpu")
        assert calls == [{"attn_implementation": "sdpa"}]


def test_both_runners_exclude_preprocessing_and_formatting_from_compression_time(
    monkeypatch,
):
    import compress2json
    import end2end

    clock = [0.0]
    contexts = [{"title": "Title", "text": "Seoul."}]

    def preprocess(*args):
        clock[0] += 7
        return contexts

    def run_compressor(*args, **kwargs):
        clock[0] += 2
        return [contexts]

    def format_context(*args):
        clock[0] += 11
        return "Title: Seoul."

    class Compressor:
        device = torch.device("cpu")
        nlp = None
        compress = staticmethod(run_compressor)
        settings = staticmethod(lambda: {})

    monkeypatch.setattr(compress2json.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(compress2json, "preprocess_contexts", preprocess)
    monkeypatch.setattr(compress2json, "format_segments_for_reader", format_context)
    _, metadata = compress2json.compress_contexts_batch(
        [{"question": "Which city?", "ctxs": contexts}], 20, 1, Compressor()
    )
    assert metadata["compress_seconds_per_question"] == 2
    assert metadata["preprocess_seconds_per_question"] == 7
    pipeline = end2end.EndToEndPipeline.__new__(end2end.EndToEndPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.use_raw = False
    pipeline.use_api = True
    pipeline.reader_tokenizer = None
    pipeline.compress_contexts = run_compressor
    pipeline.generate_answers = lambda prompts: ["Seoul"]
    monkeypatch.setattr(end2end, "format_segments_for_reader", format_context)
    _, _, timing = pipeline.process_batch(["Which city?"], [contexts], [["Seoul"]])
    assert timing["compress_time_per_question"] == 2


def test_failed_reader_cancels_pending_calls(monkeypatch):
    from concurrent.futures import Future

    import utils

    submitted, shutdowns = [], []

    class Executor:
        def __init__(self, **kwargs):
            pass

        def submit(self, *args):
            future = Future()
            if not submitted:
                future.set_exception(RuntimeError("provider failed"))
            submitted.append(future)
            return future

        def shutdown(self, **kwargs):
            shutdowns.append(kwargs)
            if kwargs.get("cancel_futures"):
                for future in submitted:
                    future.cancel()

    monkeypatch.setattr(utils, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(utils, "as_completed", lambda futures: [submitted[0]])
    with pytest.raises(RuntimeError, match="provider failed"):
        utils.generate_answers_api(["A", "B", "C"], "fake model")
    assert shutdowns == [{"wait": False, "cancel_futures": True}]
    assert all(future.cancelled() for future in submitted[1:])
