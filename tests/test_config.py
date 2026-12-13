from quantfund.config import Settings


def test_settings_load_quantfund_values_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "QUANTFUND_API_KEY=local-secret\n"
        "QUANTFUND_LLM_MODEL=research-model\n"
        "QUANTFUND_DATABASE_URL=sqlite:///./local.db\n"
        "QUANTFUND_CODE_VERSION=commit-test\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.api_key == "local-secret"
    assert settings.llm_model == "research-model"
    assert settings.database_url == "sqlite:///./local.db"
    assert settings.code_version == "commit-test"
