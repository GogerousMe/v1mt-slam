%% INITIALIZATION

initOAT

% create pic_stim
% pic = '../input/davis_lucia_mask/0000';
% pic = '/home/cccchuaaaa/git/picture_data_base/davis_paragliding/00001';
% pic = '/home/cccchuaaaa/git/picture_data_base/moive/walk/daria_walk/in00001';
% pic_stim = '../input/davis_lucia_mask_32x32x70.dat';  %% daria_walk_call

% pic_stim = '../input/daria_walk_call_32x32x84.dat';
% pic_stim = '/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/input/davis_lucia_mask_32x32x70.dat'
% pic_stim = '/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/input/highway_32x32x100.dat'
% pic_stim = '/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/input/davis_paragliding_80x80x70.dat';
pic_stim = '/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/input/otb100_david3_80x80x252.dat';

% mode = 'gary'
% switch lower(mode)
% 	case 'gray'
% 		pic.rgb2gray();
% 	case 'rgb'
% 		pic.gray2rgb();
% end
pic = PictureStim();

for k = 1:252
%     frame = sprintf('../input/davis_lucia_mask/%05d.jpg',k);
%       frame = sprintf('/home/cccchuaaaa/git/picture_data_base/davis_paragliding/%05d.jpg',k);
      frame = sprintf('/home/cccchuaaaa/git/picture_data_base/OTB100/David3/img/%04d.jpg',k);
%       frame = sprintf('/home/cccchuaaaa/git/picture_data_base/snowboard/%05d.jpg',k);
%       frame = sprintf('/home/cccchuaaaa/git/picture_data_base/moive/walk/daria_walk/in%05d.jpg',k)
%         frame = sprintf('/home/cccchuaaaa/git/picture_data_base/moive/walk/daria_walk_call/in%05d.jpg',k)
%       frame = sprintf('/home/cccchuaaaa/git/picture_data_base/highway/input/in%06d.jpg',k);
%     createStimFromImage(frame, pic_stim, [32 32], 'gray')
    
    
    pic.add(frame,1)
    pic.resize([80 80]);
    


end
pic.rgb2gray()
pic.plot
pic.save(pic_stim);
pic.record('otb100_david3_80x80x252.avi');