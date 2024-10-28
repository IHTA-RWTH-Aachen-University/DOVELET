#include "convolution_wrap.hpp"
#include "mag_filter_bank_wrap.hpp"
#include "simo_vdl_wrap.hpp"

#include <ITAException.h>
#include <ITAFadingFunctions.hpp>
#include <ITAStatefulSmoothedGain.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE( _dovelet_core, m )
{
	nb::register_exception_translator(
	    []( const std::exception_ptr &p, void * /* unused */ )
	    {
		    try
		    {
			    std::rethrow_exception( p );
		    }
		    catch( const ITAException &e )
		    {
			    PyErr_SetString( PyExc_IndexError, e.ToString( ).c_str( ) );
		    }
	    } );

	nb::enum_<ITA::DSP::FadingFunction::FadingFunction>( m, "FadingFunction" )
	    .value( "LINEAR", ITA::DSP::FadingFunction::FadingFunction::LINEAR )
	    .value( "COSINE", ITA::DSP::FadingFunction::FadingFunction::COSINE )
	    .value( "COSINE_SQUARE", ITA::DSP::FadingFunction::FadingFunction::COSINE_SQUARE )
	    .value( "QUADRATIC", ITA::DSP::FadingFunction::FadingFunction::QUADRATIC )
	    .value( "CUBIC", ITA::DSP::FadingFunction::FadingFunction::CUBIC )
	    .value( "SQUARE_ROOT", ITA::DSP::FadingFunction::FadingFunction::SQUARE_ROOT )
	    .value( "EXPONENTIAL", ITA::DSP::FadingFunction::FadingFunction::EXPONENTIAL )
	    .value( "LOGARITHMIC", ITA::DSP::FadingFunction::FadingFunction::LOGARITHMIC );

	nb::enum_<ITA::DSP::FadingFunction::FadingDirection>( m, "FadingDirection" )
	    .value( "FADE_IN", ITA::DSP::FadingFunction::FadingDirection::FADE_IN )
	    .value( "FADE_OUT", ITA::DSP::FadingFunction::FadingDirection::FADE_OUT );

	m.def( "fading_function", &ITA::DSP::FadingFunction::fading_func, "fading_fraction"_a, "sign"_a, "func"_a = ITA::DSP::FadingFunction::FadingFunction::LINEAR,
	       "Fading function for fading in/out audio signals" );

	nb::enum_<EVDLAlgorithm>( m, "VDLAlgorithm" )
	    .value( "SWITCH", EVDLAlgorithm::SWITCH )
	    .value( "CROSSFADE", EVDLAlgorithm::CROSSFADE )
	    .value( "LINEAR_INTERPOLATION", EVDLAlgorithm::LINEAR_INTERPOLATION )
	    .value( "WINDOWED_SINC_INTERPOLATION", EVDLAlgorithm::WINDOWED_SINC_INTERPOLATION )
	    .value( "CUBIC_SPLINE_INTERPOLATION", EVDLAlgorithm::CUBIC_SPLINE_INTERPOLATION );

	nb::class_<SIMOVariableDelayLine>( m, "SIMOVDL" )
	    .def( nb::init<double, int, int, EVDLAlgorithm>( ), "sample_rate"_a, "block_size"_a, "max_delay_samples"_a, "vdl_algorithm"_a = EVDLAlgorithm::CROSSFADE )
	    .def( "add_cursor", &SIMOVariableDelayLine::add_cursor )
	    .def( "set_delay_time", &SIMOVariableDelayLine::set_delay_time, "cursor_id"_a, "delay"_a )
	    .def( "set_delay", &SIMOVariableDelayLine::set_delay, "cursor_id"_a, "delay"_a )
	    .def( "increment", &SIMOVariableDelayLine::increment )
	    .def( "read_block", &SIMOVariableDelayLine::read_block, "cursor_id"_a )
	    .def( "read_block_and_increment", &SIMOVariableDelayLine::read_block_and_increment )
	    .def( "write_block", &SIMOVariableDelayLine::write_block, "data"_a );

	nb::enum_<ThirdOctFilterBankRealization>( m, "ThirdOctFilterBankRealization" )
	    .value( "FIR_SPLINE_LINEAR_PHASE", ThirdOctFilterBankRealization::FIR_SPLINE_LINEAR_PHASE )
	    .value( "IIR_BIQUADS_ORDER10", ThirdOctFilterBankRealization::IIR_BIQUADS_ORDER10 )
	    .value( "IIR_BURG_ORDER4", ThirdOctFilterBankRealization::IIR_BURG_ORDER4 )
	    .value( "IIR_BURG_ORDER10", ThirdOctFilterBankRealization::IIR_BURG_ORDER10 )
	    .export_values( );

	nb::class_<MagnitudeFilterBank>( m, "MagnitudeFilterBank" )
	    .def( nb::init<double, int, ThirdOctFilterBankRealization>( ), "sample_rate"_a, "block_size"_a, "method"_a )
	    .def( "process", &MagnitudeFilterBank::process, "input"_a )
	    .def( "set_magnitudes", &MagnitudeFilterBank::set_magnitudes, "magnitudes"_a, "smooth_changeover"_a = true );

	nb::class_<ITA::DSP::StatefulSmoothedGain> state_gain( m, "StatefulSmoothedGain" );

	nb::enum_<ITA::DSP::StatefulSmoothedGain::FadingMode>( state_gain, "FadingMode" )
	    .value( "LINEAR", ITA::DSP::StatefulSmoothedGain::FadingMode::LINEAR )
	    .value( "COSINE_SQUARE", ITA::DSP::StatefulSmoothedGain::FadingMode::COSINE_SQUARE )
	    .value( "SMART_COSINE", ITA::DSP::StatefulSmoothedGain::FadingMode::SMART_COSINE );

	state_gain
	    .def( nb::init<double, ITA::DSP::StatefulSmoothedGain::FadingMode>( ), "initial_gain"_a = 0.0,
	          "fading_mode"_a = ITA::DSP::StatefulSmoothedGain::FadingMode::COSINE_SQUARE )
	    .def( "set_gain", &ITA::DSP::StatefulSmoothedGain::SetGain, "gain"_a, "force_instant"_a = false )
	    .def(
	        "process",
	        []( ITA::DSP::StatefulSmoothedGain &obj, nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> input )
	        {
		        const auto block_size = input.shape( 0 );
		        ITASampleBuffer buffer( block_size );
		        buffer.write( input.data( ), block_size, 0 );

		        obj.Process( buffer );

		        auto output = new float[block_size];
		        std::memcpy( output, buffer.GetData( ), block_size * sizeof( float ) );
		        nb::capsule owner( output, []( void *p ) noexcept { delete[](float *)p; } );

		        return nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy>( output, { static_cast<size_t>( block_size ) }, owner );
	        },
	        "input"_a );

	nb::class_<UPConvolution> up_conv( m, "UPConvolution" );

	nb::enum_<UPConvolution::FadingFunction>( up_conv, "ExchangeFunction" )
	    .value( "SWITCH", UPConvolution::FadingFunction::SWITCH )
	    .value( "LINEAR", UPConvolution::FadingFunction::LINEAR )
	    .value( "COSINE_SQUARE", UPConvolution::FadingFunction::COSINE_SQUARE );

	up_conv.def( nb::init<int, int>( ), "block_size"_a, "max_filter_length"_a )
	    .def( "process", &UPConvolution::process, "input"_a )
	    .def( "set_impulse_response", &UPConvolution::set_impulse_response, "impulse_response"_a, "smooth_changeover"_a = true )
	    .def( "set_gain", &UPConvolution::set_gain, "gain"_a, "force_instant"_a = false )
	    .def_prop_ro( "gain", &UPConvolution::get_gain )
	    .def_prop_rw( "fading_length", &UPConvolution::get_fading_length, &UPConvolution::set_fading_length )
	    .def_prop_rw( "filter_exchange_function", &UPConvolution::get_filter_exchange_function, &UPConvolution::set_filter_exchange_function );
}