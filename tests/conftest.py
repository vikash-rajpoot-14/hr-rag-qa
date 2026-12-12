import os

# Unit tests use fakes; never send their traces to Langfuse, even if .env has keys.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
