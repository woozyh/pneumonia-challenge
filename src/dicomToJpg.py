#!/usr/bin/python3.12.3


from concurrent.futures import ThreadPoolExecutor
from shutil             import move
from json               import load
from os    import (
    path,
    listdir,
)
from cv2   import (
    imread,
    imwrite,
    resize,
    IMREAD_GRAYSCALE
)


class DicomToJpg(object):
    """
    Converting dicom with compressed png content to png.

    :meme: __file__ must be dicomToPng, since compressed
    content is png not jpg which mentioned wrongly on doc
    by maker.
    """

    ANNOTATION_LABELS: dict = {
        4: "normal",
        2: "normal",
        3: "pneumonia",
        1: "pneumonia",
        None: "unknown",
        
    }

    def __init__(self, basePath: str, jsonName: str) -> None:
        """
        Reading the path and finding the exact path of dicom files.

        :param path: base path of dicom files
        :returns: None
        """

        self.basePath: str = basePath
        self.jsonPath: str = path.join(self.basePath, jsonName)

        try:

            if path.exists(self.basePath):
                with open(self.jsonPath, "r") as jsonFile:
                    self.filesPath = [f"{p['StudyInstanceUID']}/{p['SeriesInstanceUID']}/{p['SOPInstanceUID']}" for p in load(jsonFile)["datasets"][0]["annotations"]]

                with ThreadPoolExecutor(max_workers = 4) as thread:
                    thread.submit(self.convert, self.filesPath[:7000])
                    thread.submit(self.convert, self.filesPath[7000:14000])
                    thread.submit(self.convert, self.filesPath[14000:21000])
                    thread.submit(self.convert, self.filesPath[21000:])

                with ThreadPoolExecutor(max_workers = 4) as thread:
                    thread.submit(self.reduceSize, self.filesPath[:7000])
                    thread.submit(self.reduceSize, self.filesPath[7000:14000])
                    thread.submit(self.reduceSize, self.filesPath[14000:21000])
                    thread.submit(self.reduceSize, self.filesPath[21000:])

                self.changePath()

            else:
                raise Exception(f"The json file path which you send is not correct. {self.jsonPath}")

        except Exception as er:
            print(er)
            exit()

    def convert(self, filesPath: list[str]) -> None:
        """
        Converting each dicom file to jpg format.

        :param filesPath: a list of path which must do process. 
        :return: None
        """

        for _file in filesPath:
            _path = path.join(self.basePath, _file)

            if path.exists(_path+".dcm"):
                with open(path.join(self.basePath, _path+".dcm"), "rb") as dicomFile:
                    
                    dicom = dicomFile.read()
                    dataStart = dicom.find(b"\xff\xd8\xff\xdb")
                    dataEnd = dataStart + int(dicom[dataStart-4 : dataStart].hex()[::-1], 16) 
                    jpgData = dicom[dataStart : dataEnd]

                    with open(_path+".jpg", "wb") as jpgFile:
                        jpgFile.write(jpgData)
            else:
                continue

    def reduceSize(self, filesPath: list[str]) -> None:
        """
        Reducing the size of images to help the preprocessing.

        :param filesPath: a list of path which must do process. 
        :return: None
        """

        for _file in filesPath:
            _path = path.join(self.basePath, _file+".jpg")

            if path.exists(_path):
                imwrite(_path, resize(imread(_path, IMREAD_GRAYSCALE), dsize=(512, 512)))

    def changePath(self,) -> None:
        """
        Moving the files to related label directories.

        :param: None
        :return: None
        """

        with open(self.jsonPath) as jsonFile:
            _paths: list[str] = [(patient["StudyInstanceUID"], self.ANNOTATION_LABELS[patient["annotationNumber"]]) for patient in load(jsonFile)["datasets"][0]["annotations"]]

        for tple in _paths:
            try:
                src = path.join(self.basePath, tple[0])
                dst = path.join(self.basePath, tple[1])

                move(src, dst)
            except Exception:
                print(tple)
                continue

if __name__ == "__main__":

    dtjIns: DicomToJpg = DicomToJpg(
        basePath="/home/woozy/mine/cvfinal/dataset/",
        jsonName="pneumonia-challenge-annotations-original_2018.json",
    )
