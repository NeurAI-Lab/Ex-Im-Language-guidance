import torch
import cv2
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

# def get_text_embeddings(text_encoder, class_ids, device, class_names=None, prompt='a '):
#     # self.metadata = MetadataCatalog.get(
#     #     BUILDIN_METADATA_PATH[args.vocabulary])
#     with open(GPT_PATH, 'r') as f:
#         descriptions = json.load(f)
#     sentence = []
#     for class_id in class_ids:
#         # for cifar
#         # class_name = class_names[class_id.item()]
#         # i =  1 #random.randint(0, 9)
#         #sentence.append(descriptions[class_name][i])
#         sentence.append(descriptions[class_id])
#     sentences = torch.cat([text_encoder.tokenize(sent) for sent in sentence]).to(device)
#     # texts = [prompt + x for x in vocabulary]
#     with torch.no_grad():
#         emb = text_encoder.encode_text(sentences).detach() #.permute(1, 0).contiguous().cpu()
#     return emb


class AuxiliaryNet():
    def __init__(self, args, device='cpu'):
        self.args = args
        self.device = device
        self.loss_type = self.args.loss_type
        self.attributes = ['examples', 'labels', 'logits', 'task_labels']
        # self.size = args.img_size
        # self.transform = self.get_aux_transform()

    def get_data(self, input):
        ret_tuple = torch.stack([self.transform(ee) for ee in input]).to(self.device)
        return ret_tuple

    def loss(self, out1, out2, feat1=None, feat2=None):
        if 'kl' in self.loss_type:
            loss = self.kl_loss(out1, out2)
        if 'l2' in self.loss_type:
            loss = self.l2_loss(out2, out1)
        return loss

    def collate_loss(self, final_loss, loss_ce, loss_buf_ce=0, loss_aux=0, loss_aux_mem=0, loss_aux_buf=0, loss_logit_mem=0, m1=True):

        if m1:
            str = "m1"
        else:
            str = "m2"
        final_loss[str + '_loss_ce'] = loss_ce

        if loss_buf_ce:
            final_loss[str + '_loss_buf_ce'] = loss_buf_ce
        if loss_aux:
            final_loss[str + '_loss_aux'] = loss_aux
        if loss_aux_buf:
            final_loss[str + '_loss_aux_buf'] = loss_aux_buf
        if loss_aux_mem:
            final_loss[str + '_loss_aux_mem'] = loss_aux_mem
        if loss_logit_mem:
            final_loss[str + '_loss_buf'] = loss_logit_mem

        return final_loss


class transform_sobel_edge(object):
    def __init__(self, args):
        self.gauss_ksize = 3 #args.sobel_gauss_ksize
        self.sobel_ksize = 3 #args.sobel_ksize
        self.upsample = True #args.sobel_upsample
        self.upsample_size = 64 #upsample_size
        self.shape_prob = args.shape_prob

    def __call__(self, img, boxes=None, labels=None):

        if torch.rand(1) < self.shape_prob:
            return img
        # if SAVE_SOBEL:
        #     plot(img, 'before_sobel')

        if self.upsample == True:
            curr_size = img.size[0]
            resize_up = transforms.Resize(max(curr_size, self.upsample_size), 3)
            resize_down = transforms.Resize(curr_size, 3)
            rgb = np.array(resize_up(img))
        else:
            rgb = np.array(img)

        if len(rgb.shape) != 3:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)

        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        rgb = cv2.GaussianBlur(rgb, (self.gauss_ksize, self.gauss_ksize), self.gauss_ksize)
        sobelx = cv2.Sobel(rgb, cv2.CV_64F, 1, 0, ksize=self.sobel_ksize)
        imgx = cv2.convertScaleAbs(sobelx)
        sobely = cv2.Sobel(rgb, cv2.CV_64F, 0, 1, ksize=self.sobel_ksize)
        imgy = cv2.convertScaleAbs(sobely)
        tot = np.sqrt(np.square(sobelx) + np.square(sobely))
        imgtot = cv2.convertScaleAbs(tot)
        sobel_img = Image.fromarray(cv2.cvtColor(imgtot, cv2.COLOR_GRAY2BGR))

        sobel_img = resize_down(sobel_img) if self.upsample == True else sobel_img
        # if SAVE_SOBEL:
        #     plot(sobel_img, 'sobel')

        return sobel_img