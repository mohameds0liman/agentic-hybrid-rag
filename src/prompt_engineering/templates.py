import os

import yaml
from langchain_core.prompts import PromptTemplate


class Prompts:

    def __init__(self):
        config_path=os.path.join(os.getcwd(),"config")
        prompts_config_path=os.path.join(config_path,"prompt_templates.yaml")
        with open(prompts_config_path,"r",encoding="utf-8") as f:
            self.prompt_config=yaml.safe_load(f) or {}

    def MemoryPrompt(self):
        return PromptTemplate(
            template=self.prompt_config["Memories_Template"]["Memory_Template"],
            input_variables=self.prompt_config["Memories_Template"]["input_variables"])

    def Base_Agent_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Base_Agent_Template"],
            input_variables=self.prompt_config["Agent_Template"]["input_variables"])

    def Routing_Model_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Routing_Template"]["Routing_Model_Template"],
            input_variables=self.prompt_config["Routing_Template"]["input_variables"])
            
