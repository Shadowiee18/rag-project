"""The chunk collection (store.py): its payload indexes."""

from qdrant_client.models import PayloadSchemaType

from ragapp import store


class RecordingClient:
    def __init__(self):
        self.indexes = {}

    def create_payload_index(self, name, field_name, field_schema):
        self.indexes[field_name] = field_schema


def test_every_field_search_filters_or_looks_up_by_has_an_index():
    """year, block and page_type are in every search's filter (build_filter); doc_id and chunk_index in the neighbour
    lookup. Without an index Qdrant checks the filter point by point; with one it reads the matching points from it."""
    client = RecordingClient()
    store.create_payload_indexes(client, "chunks")
    keyword, integer = PayloadSchemaType.KEYWORD, PayloadSchemaType.INTEGER
    assert client.indexes == {"doc_id": keyword, "chunk_index": integer,
                              "year": keyword, "block": keyword, "page_type": keyword}
