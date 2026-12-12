# YouTube Skijump Dataset

v2, updated August 2023

## Download

This dataset consists of images from 26 publicly available videos of triple, high, and long jump competitions on YouTube. 9 videos cover triple jump competitions, 8 videos long jump competitions and the remaining 9 videos high jump competitions. 193 different male and female athletes are present in the video footage. The links to the videos are listed in the ```video_download_links.txt``` file. Download these videos in order to retrieve the images for this dataset. Keypoint annotations and segmentation masks are included in this download package.

## Annotations

This dataset contains keypoint annotations made by hand and segmentations masks that are only partly correct and automatically retrieved. The dataset contains 2403 annotated images and is split into train/test/val subsets with 1805, 576 and 122 images, resprectively. The train and validation annotations are included in this download package. If you are interested in the test annotations as well, contact the chair via E-Mail (the currently responsible person is indicated [here](https://www.uni-augsburg.de/de/fakultaet/fai/informatik/prof/mmc/research/datensatze/)).

### Keypoints

In the ```keypoints``` folder, you can find the annotations belonging to the train, test and val split. The annotations of each subset are contained in a ```csv``` file With the following columns:

* event: The id of the video. The video ids can be found in the file ```video_indices.txt```.
* frame_num: The frame number of the image. Frames are 0-indexed.
* athlete: The name of the athlete, retrieved from the video footage.
* slowmotion: Boolean value indicating if the image belongs to a slowmotion replay or not.
* keypoint coordinates: 2D image coordinates from head, neck, r. shoulder, r. elbow, r. wrist, r. hand, l. shoulder, l. elbow, l. wrist, l. hand, r. hip, r. knee, r. ankle, r. heel, r. toe tip, l. hip, l. knee, l. ankle, l. heel, l. toe tip and their visibility (0: invisible, 1: occluded, 2: visible)

The dataset splits are created such that each athlete is only contained in one split.

### Segmentation masks

The ```segmentations``` folder contains all available segmentation masks. They are automatically generated as described in our paper. We removed the completely incorrect segmentation masks, but these are still only partly correct. This means that the segmentations for some body parts are wrong, incomplete or missing. We keep 1809 segmentation masks.
The segmentation masks are named ```<video_id>.(<frame_number>).png```. The masks belong to the bounding box output of DensePose, so they are cropped. The coordinates of the boxes are given in the ```bboxes_segmentations.csv``` file. They are listed with the coordinates of the upper left corner and the box width and height. The numbers are floats as retrieved from DensePose, you can cast them to integers to fit the segmentation mask boxes.

The ids of the body parts contained are the following:

* background: 0
* torso: 1
* head: 2
* r. hand: 3
* l. hand: 4
* l. foot: 5
* r. foot: 6
* r. thigh: 7
* l. thigh: 8
* r. lleg: 9
* l. lleg: 10
* l. uarm: 11
* r. uarm: 12
* l. farm: 13
* r. farm: 14

All masks are scaled by a factor of 10 so that the masks are visible by simply opening the mask image file. Hence, you need to divide all values by 10 before applying the ids. 


## License

If you are using this dataset, please cite the following paper

```
@InProceedings{ludwig2023all_kps,
	title		= {All Keypoints You Need: Detecting Arbitrary Keypoints on the Body of Triple, High, and Long Jump Athletes},
	author		= {Ludwig, Katja and Lorenz, Julian and Schön, Robin and Lienhart, Rainer},
	booktitle 	= {Proceedings of the IEEE/CVF International Conference on Computer Vision and Pattern Recognition (CVPR 2022 Workshops)},
	month     	= {June},
	year      	= {2023},
}
```
