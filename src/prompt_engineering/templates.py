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

    def Answer_Agent_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Answer_Model"]["Answer_Agent_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Answer_Model"]["input_variables"]
        )
    def General_Model_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["General_Model"]["General_Model_Template"],
            input_variables=self.prompt_config["Agent_Template"]["General_Model"]["input_variables"]
        )
    def Hallu_Agent_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Hallu_Model"]["Hallu_Agent_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Hallu_Model"]["input_variables"]
        )
    def Multi_Query_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Multi_Query_Model"]["Multi_Query_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Multi_Query_Model"]["input_variables"]
        )
    def init_Doc_Grade_Model(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["init_Doc_Grade_Model"]["init_Doc_Grade_Model_Template"],
            input_variables=self.prompt_config["Agent_Template"]["init_Doc_Grade_Model"]["input_variables"]
        )
    def Doc_Grade_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Doc_Grade_Model"]["Doc_Grade_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Doc_Grade_Model"]["input_variables"]
        )

    def Route_Model_Prompt(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Route_Model"]["Route_Model_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Route_Model"]["input_variables"])
            
    def Answer_Grade_Model(self):
        return PromptTemplate(
            template=self.prompt_config["Agent_Template"]["Answer_Grade_Model"]["Answer_Grade_Template"],
            input_variables=self.prompt_config["Agent_Template"]["Answer_Grade_Model"]["input_variables"])