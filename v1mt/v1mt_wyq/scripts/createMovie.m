%% INITIALIZATION

initOAT

%% CREATING THE GRATING
filename ='/home/cccchuaaaa/git/picture_data_base/moive/walk/daria_walk.avi';
mov = MovieStim(filename);
mov.resize([80 80]);
mov.rgb2gray();
mov.plot;
mov.save('../input/daria_walk_80x80x84.dat')