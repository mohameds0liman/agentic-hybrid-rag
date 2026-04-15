import os

import yaml


class App_Config:

    def __init__(self):
        config_path=os.path.join(os.getcwd(),"config")
        prompts_config_path=os.path.join(config_path,"app_config.yaml")
        with open(prompts_config_path,"r",encoding="utf-8") as f:
            self.prompt_config=yaml.safe_load(f)

    def get(self, *keys, default=None):
        data = self.prompt_config
        for key in keys:
            if not isinstance(data, dict) or key not in data:
                return default
            data = data[key]
        return data
