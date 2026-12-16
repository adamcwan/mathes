"""The assisted profile is opt-in; historical protocols retain their semantics."""
def enabled(service_or_config):
    config=(service_or_config if isinstance(service_or_config,dict) else
            getattr(getattr(service_or_config,'specialists',None),'config',{}))
    return config.get('harness_protocol')=='native_assisted_build_v1'
