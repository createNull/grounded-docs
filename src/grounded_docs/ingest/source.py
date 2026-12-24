"""What ingest offers to the rest of the package, so that the parser stays replaceable."""

from typing import Protocol

from grounded_docs.domain.document import Document


class DocumentSource(Protocol):
    def load(self) -> Document: ...
