%% INITIALIZATION

initOAT

%  use Barstim.m create different speed bar
bar = BarStim([32 32],'w')

% create diffent direction
 for dir=(0:7)*45
     bar.add(20, dir,0.125,1,2,10);
 end
%  bar.add(80, 135,0.125,1,3,15);
 bar.plot;
 bar.save('/home/cccchuaaaa/git/例程-CARL/5_motion_energy/input/grating_0125.dat'); %/home/cccchuaaaa/git/CARLsim6/projects/v1mt_xwz/input
 bar.save('/home/cccchuaaaa/git/CARLsim6/projects/v1mt_xwz/input/grating_0125.dat')
