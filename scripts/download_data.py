"""Prepare only the data source explicitly selected in the configuration."""
from uplift.model import prepare
from uplift.run import config

if __name__ == "__main__":
    prepare(config())
