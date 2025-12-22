from databricks.connect import DatabricksSession


def get_spark_session(profile: str | None = None) -> DatabricksSession:
    builder = DatabricksSession.builder.serverless(enabled=True).withEnvironment(
        "dev-2"
    )
    if profile is not None:
        builder = builder.profile(profile)
    return builder.getOrCreate()
