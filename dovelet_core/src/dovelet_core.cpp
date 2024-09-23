#include "simo_vdl_wrap.hpp"

#include <ITAException.h>
#include <ITAFadingFunctions.hpp>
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
}