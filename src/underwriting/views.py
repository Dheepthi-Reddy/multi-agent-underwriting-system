"""Views: what each agent may see, built from the case record when its step starts."""


def enrichment_view(record, lookups, *, as_of):
    raise NotImplementedError
