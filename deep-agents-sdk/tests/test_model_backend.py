"""Building the Anthropic chat model from its config."""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from pydantic import SecretStr, ValidationError

from deep_agents_sdk.config import ModelConfig
from deep_agents_sdk.integrations.deepagents.builder import build_model


class TestModelConfig:
    @pytest.mark.unit
    def test_it_builds_a_direct_api_client(self):
        model = build_model(
            ModelConfig(api_key=SecretStr("sk-ant-test"), anthropic_model_id="claude-sonnet-4-6")
        )
        assert isinstance(model, ChatAnthropic)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("missing", "kwargs"),
        [
            ("api_key", {"anthropic_model_id": "claude-sonnet-4-6"}),
            ("anthropic_model_id", {"api_key": SecretStr("sk-ant-test")}),
        ],
    )
    def test_the_key_and_model_are_required(self, missing, kwargs):
        with pytest.raises(ValidationError) as excinfo:
            ModelConfig(**kwargs)

        assert missing in str(excinfo.value)

    @pytest.mark.unit
    def test_a_removed_backend_field_is_rejected(self):
        with pytest.raises(ValidationError):
            ModelConfig(
                backend="bedrock",
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-4-6",
            )


class TestTemperature:
    @pytest.mark.unit
    def test_temperature_is_omitted_unless_configured(self):
        # claude-sonnet-4-6 rejects the parameter with a 400 rather than
        # ignoring it, so it cannot be sent unconditionally.
        model = build_model(
            ModelConfig(
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-4-6",
            )
        )

        assert model.temperature is None

    @pytest.mark.unit
    def test_an_explicit_temperature_is_still_sent(self):
        model = build_model(
            ModelConfig(
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-4-6",
                temperature=0.2,
            )
        )

        assert model.temperature == 0.2

    @pytest.mark.unit
    def test_unset_is_the_default(self):
        config = ModelConfig(api_key=SecretStr("k"), anthropic_model_id="claude-sonnet-5")
        assert config.temperature is None


class TestEffort:
    @pytest.mark.unit
    def test_effort_is_omitted_unless_configured(self):
        model = build_model(
            ModelConfig(
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-5",
            )
        )

        assert model.reasoning_effort is None

    @pytest.mark.unit
    def test_configured_effort_reaches_the_request(self):
        model = build_model(
            ModelConfig(
                api_key=SecretStr("sk-ant-test"),
                anthropic_model_id="claude-sonnet-5",
                effort="low",
            )
        )

        assert model.reasoning_effort == "low"
        params = model._get_request_payload([("user", "hi")])
        assert params["output_config"]["effort"] == "low"
