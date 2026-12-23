"""Backends: how to load and run a model, one per Hub library.

The Hub tells which library a model is made with (``library_name``). Each
backend below loads the models of one library and runs them for the tasks it
supports. The tasks themselves (input, options, web form) are shared and
defined in ``hfloader.tasks``.

* ``transformers``: every task of ``hfloader.tasks`` that has a pipeline
  adapter, run with ``transformers.pipeline()``;
* ``timm``: image-classification, run with ``timm.create_model()``;
* ``sentence-transformers``: sentence-similarity and feature-extraction,
  run with ``SentenceTransformer``.

Safety is the same for all of them: the model is pinned to the commit its
eligibility was checked on, only ``safetensors`` weights are used, and no
code from the repository is ever run. The ``timm`` and
``sentence-transformers`` backends download only weights in ``safetensors``
and plain configuration/tokenizer files, so no pickle file is even fetched.

To support another library, add a backend class and register it in
``BACKENDS``; the eligibility rules (``hfloader.hub``) and the catalogue
(``hfloader.filter_models``) pick it up from there.
"""

import logging

from hfloader import config, tasks

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)


def _snapshot(spec, patterns):
    """Download the files of `spec` that match `patterns`, at its commit.

    Returns the local folder. The files go to the Hugging Face cache
    (``HF_HOME``), like those that ``transformers`` downloads itself.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=spec.model_id,
        revision=spec.sha or config.MODEL_REVISION,
        allow_patterns=list(patterns),
        token=config.HF_TOKEN,
    )


class TransformersBackend:
    """Models of the ``transformers`` library, run with ``pipeline()``."""

    library = "transformers"

    @property
    def tasks(self):
        return frozenset(
            name for name, spec in tasks.TASKS.items() if spec.run is not None
        )

    def load(self, spec, device):
        from transformers import pipeline

        hub_kwargs = {
            # Pin the commit the eligibility rules were checked on.
            "revision": spec.sha or config.MODEL_REVISION,
            "token": config.HF_TOKEN,
            # Never run code that comes with a model repository.
            "trust_remote_code": False,
        }
        return pipeline(
            task=spec.task,
            model=spec.model_id,
            device=device,
            # Load safetensors weights only, never pickle files, even if the
            # repository also has them.
            model_kwargs={"use_safetensors": True},
            **hub_kwargs,
        )

    def run(self, task, runner, data, options):
        return tasks.run_task(task, runner, data, options)


class TimmModel:
    """A loaded ``timm`` model with its preprocessing and labels."""

    def __init__(self, model, transform, labels, device):
        self.model = model
        self.transform = transform
        self.labels = labels
        self.device = device

    def classify(self, image, top_k=5):
        import torch

        batch = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.model(batch).softmax(dim=-1)[0]
        top_k = max(1, min(int(top_k), probs.shape[-1]))
        scores, indices = probs.topk(top_k)
        return [
            {"label": self.label(int(index)), "score": float(score)}
            for score, index in zip(scores, indices)
        ]

    def embed(self, image, pooling="mean"):
        """The image's embedding: the features before the classifier.

        "mean" gives one vector, pooled as the model was trained (average or
        class token); "none" gives the features of every patch or position.
        """
        import torch

        batch = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.forward_features(batch)
            if pooling == "none":
                vectors = features[0]
                if vectors.dim() == 3:  # CNN feature map: channels x H x W
                    vectors = vectors.flatten(1).transpose(0, 1)
                return tasks.pooled(vectors.cpu().numpy(), "none")
            vector = self.model.forward_head(features, pre_logits=True)[0]
        vector = vector.cpu().numpy()
        return {
            "pooling": "model",
            "shape": list(vector.shape),
            "embedding": vector.tolist(),
        }

    def label(self, index):
        if self.labels and index < len(self.labels):
            return self.labels[index]
        return str(index)


def timm_labels(model):
    """Class names of a ``timm`` model, or None if unknown.

    Uses the names the repository declares (``label_descriptions``, then
    ``label_names``), and otherwise the ImageNet names when the number of
    classes matches an ImageNet subset.
    """
    cfg = getattr(model, "pretrained_cfg", None) or {}
    names = cfg.get("label_names")
    descriptions = cfg.get("label_descriptions")
    if isinstance(descriptions, dict) and names:
        return [descriptions.get(name, name) for name in names]
    if isinstance(descriptions, (list, tuple)) and descriptions:
        return list(descriptions)
    if names:
        return list(names)

    from timm.data import ImageNetInfo, infer_imagenet_subset

    subset = infer_imagenet_subset(model)
    if subset is None:
        return None
    info = ImageNetInfo(subset)
    return [info.index_to_description(i) for i in range(info.num_classes())]


class TimmBackend:
    """Image classifiers and image encoders of the ``timm`` library."""

    library = "timm"
    tasks = frozenset({"image-classification", "image-feature-extraction"})
    # config.json describes the architecture; model.safetensors the weights
    files = ("*.safetensors", "*.json")

    def load(self, spec, device):
        import timm

        folder = _snapshot(spec, self.files)
        model = timm.create_model(f"local-dir:{folder}", pretrained=True)
        model = model.eval().to(device)
        data_config = timm.data.resolve_model_data_config(model)
        transform = timm.data.create_transform(**data_config, is_training=False)
        return TimmModel(model, transform, timm_labels(model), device)

    def run(self, task, runner, data, options):
        kwargs = tasks.task_options(task, options)
        if task == "image-feature-extraction":
            return tasks.to_jsonable(runner.embed(data, **kwargs))
        return tasks.to_jsonable(runner.classify(data, **kwargs))


class SentenceTransformersBackend:
    """Embedding models of the ``sentence-transformers`` library."""

    library = "sentence-transformers"
    tasks = frozenset({"sentence-similarity", "feature-extraction"})
    # weights, configuration of every module (incl. 1_Pooling/...) and the
    # tokenizer files (vocab.txt, merges.txt, sentencepiece models)
    files = ("*.safetensors", "*.json", "*.txt", "*.model")

    def load(self, spec, device):
        from sentence_transformers import SentenceTransformer

        folder = _snapshot(spec, self.files)
        return SentenceTransformer(folder, device=device, trust_remote_code=False)

    def run(self, task, runner, data, options):
        kwargs = tasks.task_options(task, options)
        if task == "sentence-similarity":
            return tasks.to_jsonable(similarity(runner, data, **kwargs))
        return tasks.to_jsonable(embed(runner, data, **kwargs))


def similarity(model, text, sentences=""):
    """Cosine similarity of each of `sentences` (one per line) to `text`."""
    others = [line.strip() for line in (sentences or "").splitlines()]
    others = [line for line in others if line]
    if not others:
        raise ValueError("Give at least one sentence to compare (one per line).")
    vectors = model.encode(
        [text] + others, convert_to_numpy=True, normalize_embeddings=True
    )
    scores = vectors[1:] @ vectors[0]
    return [
        {"sentence": sentence, "score": float(score)}
        for sentence, score in zip(others, scores)
    ]


def embed(model, text, pooling="mean"):
    """The model's sentence embedding ("mean"), or one vector per token."""
    if pooling == "none":
        vectors = model.encode(text, output_value="token_embeddings")
        if hasattr(vectors, "cpu"):  # a torch tensor
            vectors = vectors.cpu().numpy()
        return tasks.pooled(vectors, "none")
    vector = model.encode(text, convert_to_numpy=True)
    # the model applies its own pooling (mean, CLS, ...) as it was trained
    return {
        "pooling": "model",
        "shape": list(vector.shape),
        "embedding": vector.tolist(),
    }


BACKENDS = {
    backend.library: backend
    for backend in (
        TransformersBackend(),
        TimmBackend(),
        SentenceTransformersBackend(),
    )
}

SUPPORTED_LIBRARIES = tuple(BACKENDS)


def for_spec(spec):
    """Return the backend for the library of `spec`."""
    try:
        return BACKENDS[spec.library]
    except KeyError:
        raise RuntimeError(
            f"Library '{spec.library}' of model '{spec.model_id}' is not "
            "supported. Supported libraries: " + ", ".join(SUPPORTED_LIBRARIES)
        ) from None


def libraries_for_task(task):
    """The libraries whose backend can serve `task`, in BACKENDS order."""
    return [name for name, backend in BACKENDS.items() if task in backend.tasks]
