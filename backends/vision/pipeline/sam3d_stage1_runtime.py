"""SAM3D stage-1 loader: no mesh/texture/GS or separate depth model allocation."""
import os
import sys
import time
from pathlib import Path


def load_stage1(weights, source):
    os.environ['LIDRA_SKIP_INIT']='true'
    os.environ['ATTN_BACKEND']='sdpa'
    os.environ['SPARSE_ATTN_BACKEND']='sdpa'
    sys.path.insert(0,str(Path(source).resolve()))
    sys.path.insert(0,str(Path(source).resolve().parent/'MoGe'))
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap

    class Stage1Only(InferencePipelinePointMap):
        def init_slat_generator(self,*a,**k):return None
        def init_slat_decoder_gs(self,*a,**k):return None
        def init_slat_decoder_mesh(self,*a,**k):return None
        def init_slat_condition_embedder(self,*a,**k):return None
        def override_slat_generator_cfg_config(self,*a,**k):return None
        def init_ss_condition_embedder(self,config_path,checkpoint_path):
            from sam3d_objects.model.io import filter_and_remove_prefix_state_dict_fn
            config=OmegaConf.load(Path(self.workspace_dir)/config_path)['module']['condition_embedder']['backbone']
            # All DINO backbone parameters are present in the SAM3D checkpoint.
            # Instantiate the official architecture locally, then strictly load
            # those parameters instead of downloading a redundant DINO checkpoint.
            for entry in config.embedder_list:
                module=entry[0]
                if str(module.get('_target_','')).endswith('.Dino'):
                    module.repo_or_dir=str(Path(source).resolve().parent/'dinov2-sam3d')
                    module.source='local'
                    module.backbone_kwargs={'pretrained':False}
            return self.instantiate_and_load_from_pretrained(config,
                str(Path(self.workspace_dir)/checkpoint_path),
                state_dict_fn=filter_and_remove_prefix_state_dict_fn('_base_models.condition_embedder.'),
                device=self.device)
        def run(self,*a,**k):
            if not k.get('stage1_only'):raise ValueError('This runtime supports stage1_only=True only')
            if k.get('pointmap') is None:raise ValueError('A shared, adapted pointmap is required')
            return super().run(*a,**k)

    config=OmegaConf.load(Path(weights)/'pipeline.yaml')
    del config['_target_']
    config.workspace_dir=str(Path(weights).resolve())
    config.depth_model=None
    config.compile_model=False
    config.rendering_engine='pytorch3d'
    # No second-stage configuration is instantiated, including its conditioners.
    del config['slat_preprocessor']
    params={k:instantiate(v) if OmegaConf.is_config(v) else v for k,v in config.items()}
    start=time.perf_counter();pipe=Stage1Only(**params)
    return pipe,{'model_load_seconds':time.perf_counter()-start}
