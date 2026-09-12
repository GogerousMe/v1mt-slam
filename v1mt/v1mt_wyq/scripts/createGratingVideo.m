-+0% creating a grating video

%% INITIALIZATION

initOAT


%% CREATING THE GRATING

grating = GratingStim([7 7]);

% create diffent direction
 for dir=(0:7)*45
     grating.add(10, dir);
 end

% create one direction
% grating.add(80,315);

grating.plot;

%% SAVING TO FILE

grating.save('/home/cccchuaaaa/git/CARLsim6/projects/v1mt_wyq/input/grating7x7.dat');
