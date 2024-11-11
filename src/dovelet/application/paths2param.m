%% checks
assert(exist('itaAudio', 'class'), 'Cannot find itaAudio class. Did you add the ITA toolbox folder to the Matlab path?')

%% settings
freq_vector = linspace(0, 44100 / 2, 65); % FIR filter of length 128

%% get path list jsons
path_list_files = dir([input_dir filesep '*.json']);

%% init propagation engine
propagation = itaGeoPropagation;
propagation.freq_vector = freq_vector.';
propagation.sim_prop.orders.combined = combined_order;
propagation.sim_prop.diffraction_enabled = true;
propagation.sim_prop.diffraction_shadow_aprox = false;
propagation.sim_prop.diffraction_sign_aprox = false;
propagation.sim_prop.diffraction_sign_neg = false;

%% calculate auralization parameters
old_urban_paths = [];

% TODO, this has to be set dynamically at some point
S_R_map = struct();

for idx_frame = 1:numel(path_list_files)
    urbanPaths = ita_propagation_load_paths( [path_list_files(idx_frame).folder filesep path_list_files(idx_frame).name ] );
    
    if ~isempty(urbanPaths)

        [spreading_loss, diffraction_gain, delay, air_attenuation, ...
            object_interaction, object_interaction_phase, ...
            source_wf_normal, receiver_wf_normal, valid, ~] = ...
            propagation.wavefront_coeffs(urbanPaths);

        for idx_path = 1:numel(urbanPaths)
            old_identifier = urbanPaths(idx_path).identifier;

            new_identifier = strrep(old_identifier, '-', '');

            urbanPaths(idx_path).identifier = new_identifier;
        end

        [paths_update, S_R_map] = ita_propagation_va_struct(urbanPaths,...
            old_urban_paths,...
            -1,...
            -1,...
            spreading_loss,...
            diffraction_gain,...
            delay,...
            source_wf_normal,...
            receiver_wf_normal,...
            air_attenuation,...
            object_interaction,...
            object_interaction_phase,...
            [], false, ...
            freq_vector, ...
            S_R_map);
    else
        warning(['Frame ' num2str(idx_frame) ' has no urban paths'])

        paths_update = struct;
        paths_update.sound_source_id = S;
        paths_update.sound_receiver_id = R;
    end
    
    old_urban_paths = urbanPaths;
    
    % save to file
    json_encoded = jsonencode(paths_update,'PrettyPrint', true);
    path_update_file_name = sprintf('path_update_block.%04d.json', idx_frame - 1);
    
    if ~exist(output_dir, 'dir')
       mkdir(output_dir)
    end
    
    fid = fopen([output_dir filesep path_update_file_name],'w');
    fprintf(fid,'%s',json_encoded);
    fclose(fid);
end