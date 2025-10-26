import json
import numpy as np
import triton_python_backend_utils as pb_utils
import onnxruntime as ort
import cv2
import os

class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args['model_config'])
        
        model_dir = os.path.join(args['model_repository'], args['model_version'])
        retinaface_path = os.path.join(model_dir, "RetinaFace_int.onnx")
        arcface_path = os.path.join(model_dir, "arcface.onnx")
        
        print(f"Looking for models in: {model_dir}")
        print(f"RetinaFace path: {retinaface_path}")
        print(f"ArcFace path: {arcface_path}")
        
        for path, name in [(retinaface_path, "RetinaFace"), (arcface_path, "ArcFace")]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} model not found at: {path}")
        
        providers = ['CPUExecutionProvider']
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        try:
            self.detection_sess = ort.InferenceSession(retinaface_path, providers=providers, sess_options=sess_options)
            detection_inputs = self.detection_sess.get_inputs()
            print(f"RetinaFace inputs: {[inp.name for inp in detection_inputs]}")
            print(f"RetinaFace input shape: {detection_inputs[0].shape}")
            self.detection_format = "NCHW" if len(detection_inputs[0].shape) == 4 and detection_inputs[0].shape[1] == 3 else "NHWC"
            print(f"Detection model expects: {self.detection_format} format")
        except Exception as e:
            raise RuntimeError(f"Failed to load RetinaFace model: {str(e)}")
        
        try:
            self.embedding_sess = ort.InferenceSession(arcface_path, providers=providers, sess_options=sess_options)
            embedding_inputs = self.embedding_sess.get_inputs()
            print(f"ArcFace inputs: {[inp.name for inp in embedding_inputs]}")
            print(f"ArcFace input shape: {embedding_inputs[0].shape}")
            self.embedding_format = "NCHW" if len(embedding_inputs[0].shape) == 4 and embedding_inputs[0].shape[1] == 3 else "NHWC"
            print(f"Embedding model expects: {self.embedding_format} format")
        except Exception as e:
            raise RuntimeError(f"Failed to load ArcFace model: {str(e)}")
        
        self.cfg = {
            "name": "mobilenet0.25",
            "min_sizes": [[16, 32], [64, 128], [256, 512]],
            "steps": [8, 16, 32],
            "variance": [0.1, 0.2],
            "clip": False,
        }
        self.input_size = [608, 640]
        self.target_height = 608
        self.target_width = 640
        
        self.template_landmarks = np.array([
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041]
        ], dtype=np.float32)
        
        self.conf_threshold = 0.4
        self.nms_threshold = 0.85
        self.vis_thres = 0.3
        
        self.priors = self._generate_priors()
        print("Model initialized successfully")

    def _generate_priors(self):
        """Generate exactly 15960 anchors to match model output"""
        feature_maps = [[76, 80], [38, 40], [19, 20]]  # Matches input [608, 640] and strides [8, 16, 32]
        min_sizes = self.cfg["min_sizes"]
        steps = self.cfg["steps"]
        
        anchors = []
        for k, f in enumerate(feature_maps):
            min_size = min_sizes[k]
            step = steps[k]
            for i in range(f[0]):  # Height
                for j in range(f[1]):  # Width
                    for size in min_size:
                        s_kx = size / self.target_width
                        s_ky = size / self.target_height
                        cx = (j + 0.5) * step / self.target_width
                        cy = (i + 0.5) * step / self.target_height
                        anchors.append([cx, cy, s_kx, s_ky])
        
        anchors = np.array(anchors, dtype=np.float32)
        expected_count = 76 * 80 * 2 + 38 * 40 * 2 + 19 * 20 * 2  # 15960
        print(f"Generated {anchors.shape[0]} anchors, expected {expected_count}")
        if anchors.shape[0] != expected_count:
            raise ValueError(f"Anchor count mismatch: got {anchors.shape[0]}, expected {expected_count}")
        return anchors

    def _decode_boxes(self, loc, priors):
        boxes = np.concatenate((
            priors[:, :2] + loc[:, :2] * self.cfg["variance"][0] * priors[:, 2:],
            priors[:, 2:] * np.exp(loc[:, 2:] * self.cfg["variance"][1])
        ), axis=1)
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 2:] += boxes[:, :2]
        return boxes

    def _decode_landmarks(self, landms, priors):
        landms = landms.reshape(-1, 5, 2)
        landmarks = priors[:, :2].reshape(-1, 1, 2) + landms * self.cfg["variance"][0] * priors[:, 2:].reshape(-1, 1, 2)
        return landmarks

    def _nms(self, boxes, scores, threshold):
        if len(boxes) == 0:
            return []
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]
        return keep

    def _preprocess_detection(self, img_raw):
        orig_h, orig_w = img_raw.shape[:2]
        scale_h = self.target_height / orig_h
        scale_w = self.target_width / orig_w
        scale = min(scale_h, scale_w)
        new_h = int(orig_h * scale)
        new_w = int(orig_w * scale)
        img = cv2.resize(img_raw, (new_w, new_h))
        top = (self.target_height - new_h) // 2
        bottom = self.target_height - new_h - top
        left = (self.target_width - new_w) // 2
        right = self.target_width - new_w - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(104, 117, 123))
        img = np.float32(img)
        img -= (104, 117, 123)
        if self.detection_format == "NCHW":
            img = img.transpose(2, 0, 1)
            img = np.expand_dims(img, axis=0)
        else:
            img = np.expand_dims(img, axis=0)
        print(f"Detection input shape: {img.shape}, scale: {scale}, padding: (top={top}, left={left})")
        return img, (scale, top, left, orig_w, orig_h)

    def _preprocess_embedding(self, face_img):
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = cv2.resize(face_img, (112, 112))
        face_img = (face_img.astype(np.float32) - 127.5) / 128.0
        if self.embedding_format == "NCHW":
            face_img = face_img.transpose(2, 0, 1)
            face_img = np.expand_dims(face_img, axis=0)
        else:
            face_img = np.expand_dims(face_img, axis=0)
        print(f"Embedding input shape: {face_img.shape}")
        return face_img

    def _postprocess_retinaface(self, outputs, orig_shape, padding_info):
        loc, conf, landms = outputs
        loc = loc[0]
        conf = conf[0]
        landms = landms[0]
        print(f"Model outputs - loc: {loc.shape}, conf: {conf.shape}, landms: {landms.shape}")
        
        if loc.shape[0] != self.priors.shape[0]:
            raise ValueError(f"Model output loc shape {loc.shape[0]} does not match priors {self.priors.shape[0]}")
        
        scores = conf[:, 1]
        boxes = self._decode_boxes(loc, self.priors)
        landmarks = self._decode_landmarks(landms, self.priors)
        
        print(f"Raw boxes sample: {boxes[:5]}")
        print(f"Raw landmarks sample: {landmarks[:5]}")
        
        keep_indices = scores > 0.02
        boxes = boxes[keep_indices]
        scores = scores[keep_indices]
        landmarks = landmarks[keep_indices]
        
        if len(boxes) > 0:
            keep = self._nms(boxes, scores, self.nms_threshold)
            boxes = boxes[keep]
            scores = scores[keep]
            landmarks = landmarks[keep]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            landmarks = np.zeros((0, 5, 2), dtype=np.float32)
        
        scale, top, left, orig_w, orig_h = padding_info
        boxes[:, 0] = (boxes[:, 0] * self.target_width - left) / scale
        boxes[:, 1] = (boxes[:, 1] * self.target_height - top) / scale
        boxes[:, 2] = (boxes[:, 2] * self.target_width - left) / scale
        boxes[:, 3] = (boxes[:, 3] * self.target_height - top) / scale
        landmarks[:, :, 0] = (landmarks[:, :, 0] * self.target_width - left) / scale
        landmarks[:, :, 1] = (landmarks[:, :, 1] * self.target_height - top) / scale
        
        boxes[:, 0] = np.clip(boxes[:, 0], 0, orig_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, orig_h)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, orig_w)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, orig_h)
        landmarks[:, :, 0] = np.clip(landmarks[:, :, 0], 0, orig_w)
        landmarks[:, :, 1] = np.clip(landmarks[:, :, 1], 0, orig_h)
        
        if len(scores) > 0:
            mask = scores >= self.conf_threshold
            boxes = boxes[mask]
            scores = scores[mask]
            landmarks = landmarks[mask]
        
        print(f"Final detections: {len(boxes)}")
        for i in range(min(5, len(boxes))):
            print(f"Detection {i}: score={scores[i]:.3f}, box={boxes[i]}, landmarks={landmarks[i]}")
        
        return boxes, scores, landmarks

    def draw_results(self, img_raw, boxes, landmarks, scores, output_path="debug_output.jpg"):
        img = img_raw.copy()
        for i in range(boxes.shape[0]):
            if scores[i] < self.vis_thres:
                continue
            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"{scores[i]:.3f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            for j in range(5):
                x, y = landmarks[i, j].astype(int)
                cv2.circle(img, (x, y), 3, (0, 255, 0), -1)
        cv2.imwrite(output_path, img)
        print(f"Debug image saved to {output_path}")

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT_IMAGE")
                if input_tensor is None:
                    raise ValueError("INPUT_IMAGE tensor not found")
                input_image = input_tensor.as_numpy()
                orig_h, orig_w = input_image.shape[:2]
                print(f"Input image shape: {input_image.shape}")
                
                detection_input, padding_info = self._preprocess_detection(input_image)
                det_outputs = self.detection_sess.run(None, {self.detection_sess.get_inputs()[0].name: detection_input})
                boxes, scores, landmarks = self._postprocess_retinaface(det_outputs, (orig_h, orig_w), padding_info)
                
                self.draw_results(input_image, boxes, landmarks, scores)
                
                embeddings = []
                final_boxes = []
                final_landmarks = []
                
                for i in range(len(boxes)):
                    try:
                        lm = landmarks[i]
                        print(f"Processing face {i+1} with landmarks: {lm}")
                        M, _ = cv2.estimateAffinePartial2D(lm, self.template_landmarks, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                        if M is None:
                            print(f"Face {i+1}: Affine transformation failed, using fallback")
                            x1, y1, x2, y2 = boxes[i].astype(int)
                            margin_w = int((x2 - x1) * 0.1)
                            margin_h = int((y2 - y1) * 0.1)
                            x1 = max(0, x1 - margin_w)
                            y1 = max(0, y1 - margin_h)
                            x2 = min(orig_w, x2 + margin_w)
                            y2 = min(orig_h, y2 + margin_h)
                            face_crop = input_image[y1:y2, x1:x2]
                            if face_crop.size == 0:
                                continue
                            aligned_face = cv2.resize(face_crop, (112, 112))
                        else:
                            aligned_face = cv2.warpAffine(input_image, M, (112, 112), flags=cv2.INTER_LINEAR)
                        
                        embedding_input = self._preprocess_embedding(aligned_face)
                        emb_outputs = self.embedding_sess.run(None, {self.embedding_sess.get_inputs()[0].name: embedding_input})
                        emb = emb_outputs[0][0]
                        emb = emb / np.linalg.norm(emb)
                        print(f"Face {i+1} embedding shape: {emb.shape}, norm: {np.linalg.norm(emb)}")
                        
                        embeddings.append(emb)
                        final_boxes.append(boxes[i])
                        final_landmarks.append(lm)
                    except Exception as e:
                        print(f"Error processing face {i+1}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        continue
                
                if not embeddings:
                    print("No valid faces detected")
                    embeddings = np.zeros((0, 512), dtype=np.float32)
                    final_boxes = np.zeros((0, 4), dtype=np.float32)
                    final_landmarks = np.zeros((0, 5, 2), dtype=np.float32)
                else:
                    embeddings = np.array(embeddings, dtype=np.float32)
                    final_boxes = np.array(final_boxes, dtype=np.float32)
                    final_landmarks = np.array(final_landmarks, dtype=np.float32)
                
                print(f"Returning {len(embeddings)} faces")
                
                emb_tensor = pb_utils.Tensor("EMBEDDINGS", embeddings)
                box_tensor = pb_utils.Tensor("BOXES", final_boxes)
                lm_tensor = pb_utils.Tensor("LANDMARKS", final_landmarks)
                inference_response = pb_utils.InferenceResponse(output_tensors=[emb_tensor, box_tensor, lm_tensor])
                responses.append(inference_response)
            except Exception as e:
                print(f"Error in request processing: {str(e)}")
                import traceback
                traceback.print_exc()
                error = pb_utils.TritonError(f"Error in processing: {str(e)}")
                inference_response = pb_utils.InferenceResponse(error=error)
                responses.append(inference_response)
        
        return responses

    def finalize(self):
        print("Cleaning up model")
