from .config import config
from .logger import logger
from langchain_community.embeddings import OpenVINOBgeEmbeddings
from langchain_community.document_compressors.openvino_rerank import OpenVINOReranker
from langchain_huggingface import HuggingFacePipeline
from .openvino_xpu import GenAILLM, LockedModel, make_static
import os
import re
import openvino as ov


class OpenVINOBackend:
    def __init__(self):
        self.cache_dir = config._CACHE_DIR
        self.embedding_model_id = config.EMBEDDING_MODEL_ID
        self.llm_model_id = config.LLM_MODEL_ID
        self.reranker_model_id = config.RERANKER_MODEL_ID
        self.embedding_device = config.EMBEDDING_DEVICE
        self.reranker_device = config.RERANKER_DEVICE
        self.llm_device = config.LLM_DEVICE
        self.max_tokens = config.MAX_TOKENS
        self.llm_npu_model_dir = config.LLM_NPU_MODEL_DIR or os.path.join(
            self._ovms_model_path(self.llm_model_id, self.llm_device)
        )

    @staticmethod
    def _device_slug(device: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", str(device)).lower()

    @staticmethod
    def _default_precision(device: str) -> str:
        normalized = str(device).upper()
        return "int4" if ("NPU" in normalized or "GPU" in normalized) else "int8"

    @staticmethod
    def _precision_from_model_id(model_id: str):
        short_name = str(model_id).split("/")[-1].lower()
        if str(model_id).startswith("OpenVINO/"):
            match = re.search(r"-(int4|int8|fp16|fp32)(-|$)", short_name)
            if match:
                return match.group(1)
        return None

    def _model_precision(self, model_id: str, device: str) -> str:
        return self._precision_from_model_id(model_id) or self._default_precision(device)

    def _ovms_model_path(self, model_id: str, device: str) -> str:
        return os.path.join(
            self.cache_dir,
            "ovms_model",
            "openvino_models",
            self._device_slug(device),
            self._model_precision(model_id, device),
            model_id,
        )

    def _encoder_kwargs(self, model_path: str, device: str) -> dict:
        kwargs = {"device": device, "compile": False}
        if device == "NPU":
            # NPU compilation takes seconds to minutes; reuse the compiled blob across restarts.
            kwargs["ov_config"] = {"CACHE_DIR": os.path.join(model_path, "model_cache")}
        return kwargs

    def _compile_encoder(self, model, device: str, npu_batch: int):
        if device == "NPU":
            # The NPU needs static shapes.
            return make_static(model, npu_batch, config.NPU_ENCODER_SEQ_LEN)
        model.compile()
        return LockedModel(model)

    def init_models(self):
        """
        Initializes the OpenVINO models for embedding, LLM, and reranking.

        Returns:
            tuple: A tuple containing the initialized embedding model, LLM model, and reranker model.
        """
        # Initialize embedding model
        embedding_model_path = self._ovms_model_path(self.embedding_model_id, self.embedding_device)
        embedding = OpenVINOBgeEmbeddings(
            model_name_or_path = embedding_model_path,
            model_kwargs = self._encoder_kwargs(embedding_model_path, self.embedding_device),
        )
        embedding.ov_model = self._compile_encoder(
            embedding.ov_model, self.embedding_device, config.NPU_EMBEDDING_BATCH
        )

        # Initialize reranker model
        reranker_model_path = self._ovms_model_path(self.reranker_model_id, self.reranker_device)
        reranker = OpenVINOReranker(
            model_name_or_path = reranker_model_path,
            model_kwargs = self._encoder_kwargs(reranker_model_path, self.reranker_device),
            top_n = config.RERANK_TOP_N,
        )
        reranker.ov_model = self._compile_encoder(
            reranker.ov_model, self.reranker_device, config.NPU_RERANKER_BATCH
        )

        if self.llm_device == "NPU":
            # The NPU LLM runs through OpenVINO GenAI (the HF pipeline path does not support it).
            llm = GenAILLM.load(
                self.llm_npu_model_dir,
                "NPU",
                max_new_tokens=self.max_tokens,
                max_prompt_tokens=config.NPU_MAX_PROMPT_LEN,
                cache_dir=os.path.join(self.llm_npu_model_dir, "model_cache"),
            )
            return embedding, llm, reranker

        # Initialize LLM
        llm_model_path = self._ovms_model_path(self.llm_model_id, self.llm_device)
        llm = HuggingFacePipeline.from_model_id(
            model_id = llm_model_path,
            task = "text-generation",
            backend = "openvino",
            model_kwargs = {
                "device": self.llm_device,
                "ov_config": {
                    "PERFORMANCE_HINT": "LATENCY",
                    "NUM_STREAMS": "1",
                    "CACHE_DIR": os.path.join(llm_model_path, "model_cache"),
                },
                "trust_remote_code": True,
            },
            pipeline_kwargs = {"max_new_tokens": self.max_tokens},
        )

        if llm.pipeline.tokenizer.eos_token_id:
            llm.pipeline.tokenizer.pad_token_id = llm.pipeline.tokenizer.eos_token_id

        return embedding, llm, reranker

    @staticmethod
    def get_available_devices():
        """
        Retrieves a list of available devices from the OpenVINO core.

        Returns:
            list: A list of available device names.
        """

        core = ov.Core()
        device_list = core.available_devices

        return device_list

    @staticmethod
    def get_device_property(device: str = ""):
        """
        Retrieves the properties of a specified device.

        Args:
            device (str): The name of the device to query. Defaults to an empty string.

        Returns:
            dict: A dictionary containing the properties of the device. The keys are property names,
                and the values are the corresponding property values. Non-serializable types are
                converted to strings. If a property value cannot be retrieved due to a TypeError,
                it is set to "UNSUPPORTED TYPE".
        """

        properties_dict = {}
        core = ov.Core()
        supported_properties = core.get_property(device, "SUPPORTED_PROPERTIES")

        for property_key in supported_properties:
            if property_key not in ('SUPPORTED_METRICS', 'SUPPORTED_CONFIG_KEYS', 'SUPPORTED_PROPERTIES'):
                try:
                    property_val = core.get_property(device, property_key)

                    # Convert non-serializable types to strings
                    if not isinstance(property_val, (str, int, float, bool, type(None))):
                        property_val = str(property_val)

                except TypeError:
                    property_val = "UNSUPPORTED TYPE"

                properties_dict[property_key] = property_val

        return properties_dict
