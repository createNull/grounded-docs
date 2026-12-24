"""Command line entry point: `gdocs`."""

import hashlib
from pathlib import Path
from typing import Annotated

import typer

from grounded_docs.config import DatabaseSettings
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.llm.adapters.ollama import OllamaEmbedder
from grounded_docs.retrieval.embedder import MODEL_ID
from grounded_docs.retrieval.indexing import UnknownVersionError, index_version
from grounded_docs.store.db import connect
from grounded_docs.store.repository import load_file_sha256, save_document

app = typer.Typer()


@app.callback()
def main() -> None:
    """Command line for grounded-docs."""


@app.command()
def ingest(
    path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="The PDF to store."),
    ],
    version: Annotated[
        str, typer.Option(help="The documentation version that the PDF holds, for example v1.")
    ],
) -> None:
    """Store a PDF as one documentation version.

    Nothing happens if the version already holds this file; another file replaces the version.
    """
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    with connect(DatabaseSettings()) as conn:
        stored = load_file_sha256(conn, version)
        if stored == digest:
            message = f"{version}: unchanged, {path} is already stored"
        else:
            document = PdfSource(path, version).load()
            save_document(conn, document, digest)
            verb = "ingested" if stored is None else "replaced with"
            message = f"{version}: {verb} {len(document.sections)} sections from {path}"
    typer.echo(message)


@app.command()
def index(
    version: Annotated[str, typer.Option(help="The stored documentation version to index.")],
) -> None:
    """Chunk a stored version and embed the chunks, replacing its earlier index."""
    tokens: list[int] = []
    embedder = OllamaEmbedder(MODEL_ID, on_tokens=tokens.append)
    with connect(DatabaseSettings()) as conn:
        try:
            counts = index_version(conn, version, embedder)
        except UnknownVersionError:
            message = f"{version} is not stored; run `gdocs ingest` first"
            raise typer.BadParameter(message, param_hint="--version") from None
    typer.echo(
        f"{version}: indexed {counts['fixed']} fixed and {counts['section']} section chunks,"
        f" {sum(tokens)} tokens embedded"
    )
