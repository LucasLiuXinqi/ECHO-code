"""Decode protobuf using embedded MCAP schemas, without a vendor SDK install."""
from functools import lru_cache


@lru_cache(maxsize=32)
def payload_type(name,schema):
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    descriptor=descriptor_pb2.FileDescriptorSet.FromString(schema)
    pool=descriptor_pool.DescriptorPool(); pending=list(descriptor.file)
    while pending:
        unresolved=[]
        for file in pending:
            try: pool.Add(file)
            except TypeError: unresolved.append(file)
        if len(unresolved)==len(pending): raise ValueError(f"incomplete protobuf dependencies for {name}")
        pending=unresolved
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(name))
