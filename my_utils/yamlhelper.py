import yaml

class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True
    
    @staticmethod
    def write_yaml_noalias(data, filepath):
        """
        Save the provided data to a YAML file without using anchors or aliases.

        Args:
            data: The data to be serialized to YAML.
            filepath: The path to the output YAML file.
        """
        with open(filepath, 'w') as file:
            yaml.dump(data, file, Dumper=NoAliasDumper, default_flow_style=False)