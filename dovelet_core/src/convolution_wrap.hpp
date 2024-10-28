#ifndef CONVOLUTION_WRAP_HPP
#define CONVOLUTION_WRAP_HPP

#include <ITABaseDefinitions.h>
#include <ITAUPConvolution.h>
#include <ITAUPFilter.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>


namespace nb = nanobind;


struct UPConvolution
{
	enum class FadingFunction
	{
		SWITCH,
		LINEAR,
		COSINE_SQUARE
	};

	int m_block_size;
	int m_max_filter_length;
	ITAUPConvolution m_convolution_engine;

	UPConvolution( ) = delete;

	UPConvolution( int block_size, int max_filter_length )
	    : m_block_size( block_size )
	    , m_max_filter_length( max_filter_length )
	    , m_convolution_engine( block_size, max_filter_length )
	{
	}

	nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> process( nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> input )
	{
		auto output = new float[m_block_size];
		m_convolution_engine.Process( input.data( ), output );

		nb::capsule owner( output, []( void *p ) noexcept { delete[](float *)p; } );

		return nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy>( output, { static_cast<size_t>( m_block_size ) }, owner );
	}

	void set_impulse_response( nb::ndarray<float, nb::ndim<1>, nb::device::cpu, nb::numpy> impulse_response, bool smooth_changeover = true )
	{
		ITAUPFilter *filter = m_convolution_engine.RequestFilter( );
		filter->Load( impulse_response.data( ), std::min( static_cast<int>( impulse_response.shape( 0 ) ), m_max_filter_length ) );

		m_convolution_engine.ExchangeFilter( filter, ( smooth_changeover ? ITABase::FadingFunction::COSINE_SQUARE : ITABase::FadingFunction::SWITCH ) );
		filter->Release( );
	}

	void set_gain( float t_gain, bool t_force_instant ) { m_convolution_engine.SetGain( t_gain, t_force_instant ); }

	float get_gain( ) const { return m_convolution_engine.GetGain( ); }

	void set_fading_length( float t_length ) { m_convolution_engine.SetFilterCrossfadeLength( t_length ); }

	int get_fading_length( ) { return m_convolution_engine.GetFilterCrossfadeLength( ); }

	void set_filter_exchange_function( FadingFunction t_function )
	{
		int raw_function;
		switch( t_function )
		{
			case FadingFunction::SWITCH:
				raw_function = ITABase::FadingFunction::SWITCH;
				break;
			case FadingFunction::LINEAR:
				raw_function = ITABase::FadingFunction::LINEAR;
				break;
			case FadingFunction::COSINE_SQUARE:
				raw_function = ITABase::FadingFunction::COSINE_SQUARE;
				break;
		}

		m_convolution_engine.SetFilterExchangeFadingFunction( raw_function );
	}

	FadingFunction get_filter_exchange_function( )
	{
		auto raw_function = m_convolution_engine.GetFilterExchangeFadingFunction( );

		switch( raw_function )
		{
			case ITABase::FadingFunction::SWITCH:
				return FadingFunction::SWITCH;
			case ITABase::FadingFunction::LINEAR:
				return FadingFunction::LINEAR;
			case ITABase::FadingFunction::COSINE_SQUARE:
				return FadingFunction::COSINE_SQUARE;
		}
		return FadingFunction::SWITCH;
	}
};

#endif // SIMO_VDL_WRAP_HPP