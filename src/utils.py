#!/usr/bin/python3.12.3

from os   import path
from json import load


class MetaData(object):

    def __init__(self, basePath: str) -> None:
        """
        Initializing MetaData class.

        :param dir_: The path of cvfinal dir.
        :return:
        """

        try:
            
            if path.exists(f"{basePath}/dataset/annotations.json"):
                self.basePath = basePath
            else:
                raise Exception(f"The path for annotations is not correct check and try again. [{basePath}]")
            
        except Exception as er:
            print(er)
            exit()

    def getAnnotations(self,) -> dict[str, list]:
        """
        Extracting patients status from json file.

        :param:
        :return dict: Return the json file content.
        """

        with open(f"{self.basePath}/dataset/annotations.json", "r") as annotations:
            self.annotations = load(annotations)
            # for now we do not need the unknwon label.
            self.annotations.pop("unknown")

        return self.annotations

