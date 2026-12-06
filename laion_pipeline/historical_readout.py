"""CPU-only import of the exact released readout class. See research/original/LICENSE (Apache-2.0)."""
import math
import torch

class downproject_CLIP_split_linear(torch.nn.Module):
    def __init__(self, num_early_output=None, num_higher_output=None):
        super().__init__()
        keys = sorted(num_early_output.keys())
        for k_i in keys:
            self.add_module("final_{}_higher".format(k_i), torch.nn.Linear(512, num_higher_output[k_i]))
            getattr(self, "final_{}_higher".format(k_i)).weight.data = getattr(self, "final_{}_higher".format(k_i)).weight.data*0.5

        # non linearity helps
    def forward(self, first_layer_in, second_layer_in, last_layer_in, key_order):
        drop_p = 0.15
        # in shape torch.Size([2, 196, 768])
        # permute 1 = torch.Size([2, 768, 196])
        # permute 2 = torch.Size([2, 768, 196])

        first_layer = torch.nn.functional.dropout1d(torch.permute(first_layer_in, (0,2,1)), p=drop_p,training=self.training).permute(0,2,1)
        second_layer = torch.nn.functional.dropout1d(torch.permute(second_layer_in, (0,2,1)), p=drop_p,training=self.training).permute(0,2,1)
        flipped_first_ = self.fuse1(torch.flatten(self.act1(self.reduce_1(first_layer)) + self.reduce_2(first_layer), start_dim=1))
        flipped_second_ = self.fuse2(torch.flatten(self.act2(self.reduce_3(second_layer)) + self.reduce_4(second_layer), start_dim=1))
        early_out = torch.nn.functional.dropout(torch.cat((flipped_first_, flipped_second_), dim=1), p=drop_p, training=self.training)
        early_final = torch.nn.functional.dropout(early_out * (1.0 + self.squeeze(early_out)), p=drop_p, training=self.training)

        last_layer_in_norm = torch.nn.functional.normalize(last_layer_in, dim=1)
        # higher_out = self.reduce_5(last_layer_in)
        key_i = key_order[0]
        return torch.cat((getattr(self, "final_{}_early".format(str(key_i)))(early_final), getattr(self, "final_{}_higher".format(str(key_i)))(last_layer_in_norm)), dim=1)

    def forward_higher(self, first_layer_in, second_layer_in, last_layer_in, key_order):
        key_i = key_order[0]
        last_layer_in_norm = torch.nn.functional.normalize(last_layer_in, dim=1)
        return getattr(self, "final_{}_higher".format(str(key_i)))(last_layer_in_norm)

    def forward_early(self, first_layer_in, second_layer_in, last_layer_in, key_order):
        drop_p = 0.15
        assert not self.training
        first_layer = torch.nn.functional.dropout1d(torch.permute(first_layer_in, (0,2,1)), p=drop_p,training=self.training).permute(0,2,1)
        second_layer = torch.nn.functional.dropout1d(torch.permute(second_layer_in, (0,2,1)), p=drop_p,training=self.training).permute(0,2,1)
        flipped_first_ = self.fuse1(torch.flatten(self.act1(self.reduce_1(first_layer)) + self.reduce_2(first_layer), start_dim=1))
        flipped_second_ = self.fuse2(torch.flatten(self.act2(self.reduce_3(second_layer)) + self.reduce_4(second_layer), start_dim=1))
        early_out = torch.nn.functional.dropout(torch.cat((flipped_first_, flipped_second_), dim=1), p=drop_p, training=self.training)
        early_final = torch.nn.functional.dropout(early_out * (1.0 + self.squeeze(early_out)), p=drop_p, training=self.training)
        key_i = key_order[0]
        return getattr(self, "final_{}_early".format(str(key_i)))(early_final)
